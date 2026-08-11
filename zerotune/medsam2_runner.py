from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from .external_datasets import ExternalVideoCase
from .drift import GenericGateConfig
from .medsam2_safety import HybridSafetyLayer, MedSAM2SafePredictorAdapter, SafetyConfig
from .motion_relocation import relocate_mask_by_phase, to_grayscale_array


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _repo_commit(repo: Path) -> str:
    result = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _validate_model_inputs(args) -> tuple[Path, Path]:
    repo = Path(args.model_repo).resolve()
    if not args.model_repo or not args.checkpoint or not args.model_config:
        raise ValueError("--model-repo, --model-config and --checkpoint are required")

    checkpoint = Path(args.checkpoint).resolve()
    if not (repo / "sam2").is_dir():
        raise FileNotFoundError(f"MedSAM2 sam2 package not found under {repo}")
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    actual_commit = _repo_commit(repo)
    if not args.model_commit:
        raise ValueError("--model-commit is required for reproducible inference")
    if actual_commit != args.model_commit:
        raise RuntimeError(f"MedSAM2 commit mismatch: expected {args.model_commit}, found {actual_commit}")
    return repo, checkpoint


def _build_predictor(args):
    repo, checkpoint = _validate_model_inputs(args)
    repo_text = str(repo)
    if repo_text not in sys.path:
        sys.path.insert(0, repo_text)
    try:
        from sam2.build_sam import build_sam2_video_predictor
    except ImportError as exc:
        raise RuntimeError("MedSAM2 dependencies are not installed in this Python environment") from exc
    predictor = build_sam2_video_predictor(
        args.model_config,
        str(checkpoint),
        device=args.device,
    )
    metadata = {
        "model_repo": str(repo),
        "model_commit": args.model_commit,
        "model_config": args.model_config,
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": _sha256(checkpoint),
        "device": args.device,
    }
    return predictor, metadata


def _load_image(path: Path) -> Image.Image:
    suffix = path.suffix.lower()
    if suffix == ".npy":
        array = np.load(path)
        array = np.asarray(array)
        while array.ndim > 2:
            array = array[..., 0]
        low, high = np.percentile(array, (0.5, 99.5))
        array = np.clip(array, low, high)
        array = ((array - low) / max(high - low, 1e-6) * 255).astype(np.uint8)
        return Image.fromarray(array).convert("RGB")
    return Image.open(path).convert("RGB")


def _load_mask(path: Path) -> np.ndarray:
    if path.suffix.lower() == ".npy":
        value = np.load(path)
    elif path.suffix.lower() == ".npz":
        archive = np.load(path)
        value = archive["mask"] if "mask" in archive else archive[archive.files[0]]
    else:
        value = np.asarray(Image.open(path))
    while value.ndim > 2:
        value = value[..., 0]
    return (value > 0).astype(np.uint8)


def _prepare_video(case: ExternalVideoCase, directory: Path) -> None:
    for position, frame in enumerate(case.frames):
        image = _load_image(frame.frame_path)
        image.save(directory / f"{position:06d}.jpg", quality=100, subsampling=0)


def _seed(case: ExternalVideoCase, prompt_frame_idx: int) -> tuple[int, np.ndarray]:
    for position, frame in enumerate(case.frames):
        if frame.frame_idx == prompt_frame_idx:
            if frame.label_path is None:
                raise ValueError("prompt frame has no label")
            return position, _load_mask(frame.label_path)
    raise ValueError(f"prompt frame {prompt_frame_idx} is absent from the case")


def _case_slug(case: ExternalVideoCase) -> Path:
    clean = lambda value: "".join(char if char.isalnum() or char in "-_." else "_" for char in value)
    return Path(clean(case.dataset)) / clean(case.patient_id) / clean(case.video_id) / f"{clean(case.object_class)}.npz"


def _load_cached_masks(root: str | None, method: str | None, case: ExternalVideoCase) -> np.ndarray | None:
    if not root or not method:
        return None
    path = Path(root) / method / _case_slug(case)
    if not path.is_file():
        raise FileNotFoundError(path)
    masks = np.asarray(np.load(path)["masks"])
    if masks.shape[0] != len(case.frames):
        raise ValueError(f"cached prediction frame mismatch in {path}")
    return (masks > 0).astype(np.uint8)


def _build_phase_relocator(case: ExternalVideoCase):
    frame_cache: dict[int, np.ndarray] = {}

    def frame(position: int) -> np.ndarray:
        if position not in frame_cache:
            frame_cache[position] = to_grayscale_array(_load_image(case.frames[position].frame_path))
        return frame_cache[position]

    def relocate(previous_frame_idx: int, stable_mask: np.ndarray, current_frame_idx: int) -> np.ndarray | None:
        if previous_frame_idx == current_frame_idx:
            return None
        if previous_frame_idx < 0 or current_frame_idx < 0:
            return None
        if previous_frame_idx >= len(case.frames) or current_frame_idx >= len(case.frames):
            return None
        relocated, _ = relocate_mask_by_phase(
            frame(previous_frame_idx),
            frame(current_frame_idx),
            stable_mask,
        )
        return relocated

    return relocate

def run_video_model(case: ExternalVideoCase, prompt_frame_idx: int, args) -> dict:
    """Runner for either raw SAM2 or MedSAM2, selected by config/checkpoint."""

    predictor, metadata = _build_predictor(args)
    seed_position, seed_mask = _seed(case, prompt_frame_idx)
    with tempfile.TemporaryDirectory(prefix="medsam2_frames_") as directory:
        video_dir = Path(directory)
        _prepare_video(case, video_dir)
        state = predictor.init_state(
            video_path=str(video_dir),
            offload_video_to_cpu=True,
            offload_state_to_cpu=bool(args.offload_state),
        )
        predictor.add_new_mask(state, frame_idx=seed_position, obj_id=1, mask=seed_mask)
        outputs = np.zeros((len(case.frames), *seed_mask.shape), dtype=np.uint8)
        for frame_idx, _, logits in predictor.propagate_in_video(
            state, start_frame_idx=seed_position, reverse=False
        ):
            value = logits.detach().cpu().numpy()
            while value.ndim > 2:
                value = value[0]
            outputs[frame_idx] = value > 0
    return {"masks": outputs, "metadata": metadata}


def run_hybrid_model(case: ExternalVideoCase, prompt_frame_idx: int, args) -> dict:
    """Live MedSAM2 propagation with gated memory admission and cached SAM2 recovery."""

    predictor, metadata = _build_predictor(args)
    gate_config = GenericGateConfig()
    if args.gate_config:
        frozen = json.loads(Path(args.gate_config).read_text(encoding="utf-8-sig"))
        if "gate" not in frozen:
            raise ValueError("frozen gate config must contain a gate object")
        gate_config = GenericGateConfig(**frozen["gate"])

    assistant = _load_cached_masks(args.assistant_predictions_root, args.assistant_method, case)
    relocated = _load_cached_masks(args.relocated_predictions_root, args.relocated_method, case)
    internal_relocator = None
    if bool(getattr(args, "enable_internal_relocation", False)) and relocated is None:
        internal_relocator = _build_phase_relocator(case)
    seed_position, seed_mask = _seed(case, prompt_frame_idx)
    assistant_map = None if assistant is None else {index: mask for index, mask in enumerate(assistant)}
    relocated_map = None if relocated is None else {index: mask for index, mask in enumerate(relocated)}
    with tempfile.TemporaryDirectory(prefix="medsam2_frames_") as directory:
        video_dir = Path(directory)
        _prepare_video(case, video_dir)
        state = predictor.init_state(
            video_path=str(video_dir),
            offload_video_to_cpu=True,
            offload_state_to_cpu=bool(args.offload_state),
        )
        predictor.add_new_mask(state, frame_idx=seed_position, obj_id=1, mask=seed_mask)
        adapter = MedSAM2SafePredictorAdapter(
            predictor,
            HybridSafetyLayer(SafetyConfig(
                gate=gate_config,
                enable_recovery=not args.disable_recovery,
                recover_yellow=bool(args.recover_yellow),
                enable_memory_admission=not args.disable_memory_admission,
                memory_policy=str(getattr(args, "memory_policy", "block_non_green")),
                use_assistant=assistant is not None,
                use_relocated=relocated is not None or internal_relocator is not None,
                enable_relocated_selector=bool(getattr(args, "enable_relocated_selector", False)),
                relocated_selector_min_score_delta=float(getattr(args, "relocated_selector_min_score_delta", -0.1043)),
                relocated_selector_max_primary_iou=float(getattr(args, "relocated_selector_max_primary_iou", 0.7993)),
                relocated_selector_min_primary_iou=float(getattr(args, "relocated_selector_min_primary_iou", 0.0)),
                relocated_selector_min_stable_iou=float(getattr(args, "relocated_selector_min_stable_iou", 1.0)),
                relocated_selector_min_frame_gap=int(getattr(args, "relocated_selector_min_frame_gap", 3)),
            )),
        )
        outputs = np.zeros((len(case.frames), *seed_mask.shape), dtype=np.uint8)
        events = []
        for result in adapter.propagate(
            state,
            assistant_masks=assistant_map,
            relocated_masks=relocated_map,
            relocation_fn=internal_relocator,
            start_frame_idx=seed_position,
        ):
            outputs[result.frame_idx] = result.decision.output_mask
            actual_idx = case.frames[result.frame_idx].frame_idx
            features = dict(result.decision.features)
            events.append({
                "frame_idx": actual_idx,
                "gate_state": result.decision.gate_state,
                "reason_codes": ";".join(result.decision.reason_codes),
                "selected_source": result.decision.selected_source,
                "fallback_used": result.decision.fallback_used,
                "memory_written": result.decision.memory_written,
                "memory_policy": features.get("memory_policy", ""),
                "unresolved_red": result.decision.unresolved_red,
                "runtime_ms": result.decision.runtime_ms,
                "area": features.get("area", ""),
                "area_ratio": features.get("area_ratio", ""),
                "seed_area_ratio": features.get("seed_area_ratio", ""),
                "prev_iou": features.get("prev_iou", ""),
                "center_jump_normalized": features.get("center_jump_normalized", ""),
                "anchor_iou": features.get("anchor_iou", ""),
                "anchor_center_jump_normalized": features.get("anchor_center_jump_normalized", ""),
                "largest_component_ratio": features.get("largest_component_ratio", ""),
                "assistant_iou": features.get("assistant_iou", ""),
                "relocated_vs_medsam2_iou": features.get("relocated_vs_medsam2_iou", ""),
                "relocated_vs_last_admitted_iou": features.get("relocated_vs_last_admitted_iou", ""),
                "relocated_area_ratio": features.get("relocated_area_ratio", ""),
                "recovery_score": features.get("recovery_score", ""),
                "yellow_recovery": features.get("yellow_recovery", ""),
                "relocated_selector_used": features.get("relocated_selector_used", ""),
                "candidate_score_medsam2": features.get("candidate_score_medsam2", ""),
                "candidate_score_sam2": features.get("candidate_score_sam2", ""),
                "candidate_score_relocated_stable": features.get("candidate_score_relocated_stable", ""),
                "candidate_score_last_stable": features.get("candidate_score_last_stable", ""),
                "selected_candidate_score": features.get("selected_candidate_score", ""),
                "selected_candidate_continuity_score": features.get("selected_candidate_continuity_score", ""),
                "selected_candidate_area_score": features.get("selected_candidate_area_score", ""),
                "selected_candidate_component_score": features.get("selected_candidate_component_score", ""),
                "selected_candidate_motion_score": features.get("selected_candidate_motion_score", ""),
                "selected_candidate_boundary_score": features.get("selected_candidate_boundary_score", ""),
                "selected_candidate_hole_score": features.get("selected_candidate_hole_score", ""),
                "selected_candidate_source_penalty": features.get("selected_candidate_source_penalty", ""),
            })
    metadata["assistant_method"] = args.assistant_method
    metadata["relocated_method"] = args.relocated_method
    metadata["internal_relocation"] = bool(internal_relocator is not None)
    return {"masks": outputs, "gate_events": events, "metadata": metadata}







