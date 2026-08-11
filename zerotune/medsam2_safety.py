from __future__ import annotations

from dataclasses import dataclass, field
from contextlib import nullcontext
from time import perf_counter
from typing import Callable, Iterator, Mapping

import numpy as np

from .candidate_quality import CandidateContext, CandidateQualityConfig, score_candidate
from .drift import GenericGateConfig, classify_generic_mask, normalized_center_jump
from .mask_ops import iou, largest_component_ratio


@dataclass(frozen=True)
class SafetyConfig:
    gate: GenericGateConfig = field(default_factory=GenericGateConfig)
    max_hold_frames: int = 2
    min_recovery_score: float = 0.45
    enable_recovery: bool = True
    recover_yellow: bool = False
    yellow_recovery_reason_codes: tuple[str, ...] = ("assistant_disagreement",)
    candidate_quality: CandidateQualityConfig = field(default_factory=CandidateQualityConfig)
    enable_memory_admission: bool = True
    memory_policy: str = "block_non_green"
    use_assistant: bool = True
    use_relocated: bool = True
    enable_relocated_selector: bool = False
    relocated_selector_min_score_delta: float = -0.1043
    relocated_selector_max_primary_iou: float = 0.7993
    relocated_selector_min_primary_iou: float = 0.0
    relocated_selector_min_stable_iou: float = 1.0
    relocated_selector_min_frame_gap: int = 3
    def __post_init__(self) -> None:
        if self.max_hold_frames < 0:
            raise ValueError("max_hold_frames must be non-negative")
        if not 0 <= self.min_recovery_score <= 1:
            raise ValueError("min_recovery_score must be in [0, 1]")


@dataclass(frozen=True)
class FrameDecision:
    frame_idx: int
    gate_state: str
    reason_codes: tuple[str, ...]
    selected_source: str
    fallback_used: bool
    memory_written: bool
    unresolved_red: bool
    runtime_ms: float
    output_mask: np.ndarray
    features: dict[str, object]


@dataclass
class SafetyState:
    seed_area: int
    anchor_mask: np.ndarray
    last_admitted_mask: np.ndarray
    last_output_mask: np.ndarray
    continuous_red: int = 0
    last_admitted_frame_idx: int = 0
    last_relocated_selector_frame_idx: int = -1000000
    @classmethod
    def from_seed(cls, seed_mask: np.ndarray) -> "SafetyState":
        seed = _binary(seed_mask)
        if seed.ndim != 2 or int(seed.sum()) == 0:
            raise ValueError("seed mask must be a non-empty 2D mask")
        return cls(int(seed.sum()), seed.copy(), seed.copy(), seed.copy())


def _binary(mask: np.ndarray) -> np.ndarray:
    return (np.asarray(mask) > 0).astype(np.uint8)


def _candidate_score(mask: np.ndarray, state: SafetyState, source: str) -> float:
    context = CandidateContext(
        last_output_mask=state.last_output_mask,
        last_admitted_mask=state.last_admitted_mask,
        seed_area=state.seed_area,
    )
    return score_candidate(mask, source, context).score


def _select_recovery_candidate(
    primary: np.ndarray,
    state: SafetyState,
    config: SafetyConfig,
    assistant: np.ndarray | None,
    relocated: np.ndarray | None,
    include_last_stable: bool,
    frame_idx: int | None = None,
) -> tuple[float, str, np.ndarray, dict[str, float], dict[str, float]]:
    candidates: list[tuple[str, np.ndarray]] = []
    if config.use_assistant and assistant is not None:
        candidates.append(("sam2", assistant))
    if config.use_relocated and relocated is not None:
        candidates.append(("relocated_stable", relocated))
    candidates.append(("medsam2", primary))
    if include_last_stable:
        candidates.append(("last_stable", state.last_admitted_mask))
    context = CandidateContext(
        last_output_mask=state.last_output_mask,
        last_admitted_mask=state.last_admitted_mask,
        seed_area=state.seed_area,
    )
    scored = []
    by_source = {}
    for source, mask in candidates:
        quality = score_candidate(mask, source, context, config.candidate_quality)
        scored.append((quality.score, source, mask, quality.as_dict("selected_candidate")))
        by_source[f"candidate_score_{source}"] = quality.score
    selector_gap_ok = frame_idx is None or (frame_idx - state.last_relocated_selector_frame_idx) >= config.relocated_selector_min_frame_gap
    if config.enable_relocated_selector and relocated is not None and selector_gap_ok:
        medsam2_score = by_source.get("candidate_score_medsam2")
        relocated_score = by_source.get("candidate_score_relocated_stable")
        if medsam2_score is not None and relocated_score is not None:
            relocated_primary_iou = iou(relocated, primary)
            relocated_stable_iou = iou(relocated, state.last_admitted_mask)
            score_delta = relocated_score - medsam2_score
            if (
                score_delta >= config.relocated_selector_min_score_delta
                and relocated_primary_iou >= config.relocated_selector_min_primary_iou
                and relocated_primary_iou <= config.relocated_selector_max_primary_iou
                and relocated_stable_iou >= config.relocated_selector_min_stable_iou
            ):
                for forced_score, forced_source, forced_mask, forced_quality in scored:
                    if forced_source == "relocated_stable":
                        by_source["relocated_selector_used"] = True
                        state.last_relocated_selector_frame_idx = frame_idx if frame_idx is not None else state.last_relocated_selector_frame_idx
                        return forced_score, forced_source, forced_mask, forced_quality, by_source
    by_source["relocated_selector_used"] = False
    selectable = [item for item in scored if not (config.enable_relocated_selector and item[1] == "relocated_stable")]
    score, source, mask, selected_quality = max(
        selectable, key=lambda item: (item[0], item[1]), default=(0.0, "medsam2", primary, {})
    )
    return score, source, mask, selected_quality, by_source


def _decide_memory_written(gate_state: str, reason_codes: tuple[str, ...], config: SafetyConfig) -> bool:
    if not config.enable_memory_admission:
        return True
    if gate_state == "green":
        return True
    if gate_state == "yellow" and config.memory_policy == "selective_yellow":
        reason_set = set(reason_codes)
        return reason_set == {"assistant_disagreement"} or reason_set == {"low_assistant_agreement"}
    return False

class HybridSafetyLayer:
    """Causal, single-object output gate and recovery selector."""

    def __init__(self, config: SafetyConfig | None = None):
        self.config = config or SafetyConfig()
        self.state: SafetyState | None = None

    def reset(self, seed_mask: np.ndarray) -> None:
        self.state = SafetyState.from_seed(seed_mask)

    def process(
        self,
        frame_idx: int,
        primary_mask: np.ndarray,
        assistant_mask: np.ndarray | None = None,
        relocated_mask: np.ndarray | None = None,
    ) -> FrameDecision:
        started = perf_counter()
        if self.state is None:
            self.reset(primary_mask)
            if self.state is not None:
                self.state.last_admitted_frame_idx = frame_idx
            mask = _binary(primary_mask)
            return FrameDecision(frame_idx, "green", ("seed_prompt",), "medsam2", False, True, False,
                                 (perf_counter() - started) * 1000, mask,
                                 {"decision": "green", "area": int(mask.sum())})

        state = self.state
        primary = _binary(primary_mask)
        assistant = None if assistant_mask is None else _binary(assistant_mask)
        relocated = None if relocated_mask is None else _binary(relocated_mask)
        features = classify_generic_mask(
            primary, state.last_output_mask, state.last_admitted_mask, state.seed_area,
            self.config.gate, assistant if self.config.use_assistant else None,
            state.anchor_mask,
        )
        if relocated is not None:
            features["relocated_vs_medsam2_iou"] = float(iou(relocated, primary))
            features["relocated_vs_last_admitted_iou"] = float(iou(relocated, state.last_admitted_mask))
            features["relocated_area_ratio"] = float(int(relocated.sum()) / max(1, int(primary.sum())))
        else:
            features["relocated_vs_medsam2_iou"] = None
            features["relocated_vs_last_admitted_iou"] = None
            features["relocated_area_ratio"] = None
        gate_state = str(features["decision"])
        reason_codes = tuple(str(code) for code in features["reason_codes"])
        memory_written = _decide_memory_written(gate_state, reason_codes, self.config)
        features["memory_policy"] = self.config.memory_policy
        selected_source, selected, unresolved = "medsam2", primary, False
        yellow_recovery = (
            gate_state == "yellow"
            and self.config.enable_recovery
            and self.config.recover_yellow
            and bool(set(str(code) for code in features["reason_codes"]) & set(self.config.yellow_recovery_reason_codes))
        )

        if gate_state == "red" and self.config.enable_recovery:
            state.continuous_red += 1
            score, selected_source, selected, selected_quality, candidate_scores = _select_recovery_candidate(
                primary, state, self.config, assistant, relocated,
                include_last_stable=state.continuous_red <= self.config.max_hold_frames, frame_idx=frame_idx,
            )
            unresolved = score < self.config.min_recovery_score
            features["recovery_score"] = float(score)
            features.update(selected_quality)
            features.update(candidate_scores)
        elif yellow_recovery:
            score, selected_source, selected, selected_quality, candidate_scores = _select_recovery_candidate(
                primary, state, self.config, assistant, relocated, include_last_stable=False, frame_idx=frame_idx,
            )
            features["recovery_score"] = float(score)
            features["yellow_recovery"] = True
            features.update(selected_quality)
            features.update(candidate_scores)
        elif gate_state == "red":
            state.continuous_red += 1
            unresolved = True
        else:
            state.continuous_red = 0

        selected = _binary(selected)
        state.last_output_mask = selected.copy()
        if memory_written:
            state.last_admitted_mask = primary.copy()
            state.last_admitted_frame_idx = frame_idx
        return FrameDecision(
            frame_idx=frame_idx,
            gate_state=gate_state,
            reason_codes=reason_codes,
            selected_source=selected_source,
            fallback_used=selected_source != "medsam2",
            memory_written=memory_written,
            unresolved_red=unresolved,
            runtime_ms=(perf_counter() - started) * 1000,
            output_mask=selected,
            features=features,
        )


@dataclass(frozen=True)
class SafePropagationFrame:
    frame_idx: int
    object_ids: tuple[object, ...]
    decision: FrameDecision


class MedSAM2SafePredictorAdapter:
    """Validated adapter around the pinned MedSAM2 video predictor."""

    _REQUIRED_METHODS = (
        "propagate_in_video_preflight", "_get_obj_num", "_run_single_frame_inference",
        "_add_output_per_object", "_get_orig_video_res_output",
    )

    def __init__(self, predictor: object, safety_layer: HybridSafetyLayer | None = None):
        missing = [name for name in self._REQUIRED_METHODS if not callable(getattr(predictor, name, None))]
        if missing:
            raise RuntimeError(f"incompatible MedSAM2 predictor; missing private API: {missing}")
        self.predictor = predictor
        self.safety_layer = safety_layer or HybridSafetyLayer()

    def propagate(
        self,
        inference_state: dict,
        assistant_masks: Mapping[int, np.ndarray] | None = None,
        relocated_masks: Mapping[int, np.ndarray] | None = None,
        relocation_fn: Callable[[int, np.ndarray, int], np.ndarray | None] | None = None,
        start_frame_idx: int | None = None,
        max_frame_num_to_track: int | None = None,
        reverse: bool = False,
    ) -> Iterator[SafePropagationFrame]:
        predictor = self.predictor
        predictor.propagate_in_video_preflight(inference_state)
        output_dict = inference_state["output_dict"]
        consolidated = inference_state["consolidated_frame_inds"]
        object_ids = tuple(inference_state["obj_ids"])
        batch_size = predictor._get_obj_num(inference_state)
        if batch_size != 1:
            raise ValueError("the safety adapter evaluates one binary object at a time")
        if not output_dict["cond_frame_outputs"]:
            raise RuntimeError("a seed mask or prompt is required")
        num_frames = int(inference_state["num_frames"])
        start = min(output_dict["cond_frame_outputs"]) if start_frame_idx is None else start_frame_idx
        limit = num_frames if max_frame_num_to_track is None else max_frame_num_to_track
        if reverse:
            end = max(start - limit, 0)
            order = range(start, end - 1, -1) if start > 0 else ()
        else:
            end = min(start + limit, num_frames - 1)
            order = range(start, end + 1)

        for frame_idx in order:
            if frame_idx in consolidated["cond_frame_outputs"]:
                current_out = output_dict["cond_frame_outputs"][frame_idx]
                _, video_masks = predictor._get_orig_video_res_output(inference_state, current_out["pred_masks"])
                decision = self.safety_layer.process(frame_idx, _tensor_mask(video_masks))
                yield SafePropagationFrame(frame_idx, object_ids, decision)
                continue
            # Upstream propagate_in_video is decorated with torch.inference_mode().
            # This adapter calls the private single-frame API directly, so it must
            # provide the same context or autograd graphs accumulate in memory.
            with _inference_context():
                current_out, pred_masks = predictor._run_single_frame_inference(
                    inference_state=inference_state, output_dict=output_dict, frame_idx=frame_idx,
                    batch_size=batch_size, is_init_cond_frame=False, point_inputs=None,
                    mask_inputs=None, reverse=reverse, run_mem_encoder=True,
                )
                _, video_masks = predictor._get_orig_video_res_output(inference_state, pred_masks)
            relocated_mask = None if relocated_masks is None else relocated_masks.get(frame_idx)
            if relocated_mask is None and relocation_fn is not None and self.safety_layer.state is not None:
                relocated_mask = relocation_fn(
                    int(self.safety_layer.state.last_admitted_frame_idx),
                    self.safety_layer.state.last_admitted_mask,
                    frame_idx,
                )
            decision = self.safety_layer.process(
                frame_idx, _tensor_mask(video_masks),
                None if assistant_masks is None else assistant_masks.get(frame_idx),
                relocated_mask,
            )
            if decision.memory_written:
                key = "non_cond_frame_outputs"
                output_dict[key][frame_idx] = current_out
                predictor._add_output_per_object(inference_state, frame_idx, current_out, key)
            inference_state["frames_already_tracked"][frame_idx] = {"reverse": reverse}
            yield SafePropagationFrame(frame_idx, object_ids, decision)


def _tensor_mask(value: object) -> np.ndarray:
    if all(hasattr(value, name) for name in ("detach", "cpu", "numpy")):
        array = value.detach().cpu().numpy()
    else:
        array = np.asarray(value)
    while array.ndim > 2:
        array = array[0]
    if array.ndim != 2:
        raise ValueError(f"expected a single 2D mask, got shape {array.shape}")
    return (array > 0).astype(np.uint8)



def _inference_context():
    """Match MedSAM2 inference semantics without making torch an import-time dependency."""
    try:
        import torch
    except ImportError:
        return nullcontext()
    return torch.inference_mode()











