from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from model import run_algorithm
from zerotune.io_utils import read_mha, write_prediction


INPUT_DIR = Path(os.environ.get("GRAND_CHALLENGE_INPUT_DIR", "/input"))
OUTPUT_DIR = Path(os.environ.get("GRAND_CHALLENGE_OUTPUT_DIR", "/output"))
OUTPUT_INTERFACE = os.environ.get("GRAND_CHALLENGE_OUTPUT_INTERFACE", "trackrad-tracking")


def _load_json_value(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    with open(path, "r", encoding="utf-8") as f:
        value = json.load(f)
    if isinstance(value, dict):
        for key in ("value", "number", "text", "name"):
            if key in value:
                return value[key]
    return value


def _find_metadata_value(input_dir: Path, stems: tuple[str, ...], default: Any) -> Any:
    candidates: list[Path] = []
    for stem in stems:
        candidates.extend(input_dir.rglob(f"{stem}.json"))
        candidates.extend(input_dir.rglob(f"{stem}/*.json"))
    for path in sorted(set(candidates)):
        return _load_json_value(path, default)
    return default


def _score_frame_path(path: Path) -> tuple[int, str]:
    name = path.as_posix().lower()
    score = 0
    if "images" in name:
        score += 20
    if any(token in name for token in ("frame", "video", "image", "cine", "sequence")):
        score += 10
    if any(token in name for token in ("first_label", "first-label", "target", "label", "mask", "tracking")):
        score -= 30
    return (-score, name)


def _score_target_path(path: Path) -> tuple[int, str]:
    name = path.as_posix().lower()
    score = 0
    if any(token in name for token in ("first_label", "first-label", "target", "mask")):
        score += 20
    if "labels" in name and "first" not in name:
        score -= 15
    if any(token in name for token in ("frame", "video", "image", "cine", "sequence")):
        score -= 10
    return (-score, name)


def _find_mha_inputs(input_dir: Path) -> tuple[Path, Path]:
    mha_files = sorted(input_dir.rglob("*.mha"))
    if not mha_files:
        raise FileNotFoundError(f"No .mha files found under {input_dir}")

    frame_path = sorted(mha_files, key=_score_frame_path)[0]
    target_candidates = [path for path in mha_files if path != frame_path]
    if not target_candidates:
        raise FileNotFoundError("Could not find first-label/target .mha beside the frame input.")
    target_path = sorted(target_candidates, key=_score_target_path)[0]
    return frame_path, target_path


def _normalize_frames(frames: np.ndarray) -> np.ndarray:
    if frames.ndim != 3:
        raise ValueError(f"Expected a 3D frame stack, got shape {frames.shape}")
    return frames


def _normalize_target(target: np.ndarray, frames: np.ndarray) -> np.ndarray:
    if target.ndim == 3:
        if target.shape == frames.shape:
            target = target[:, :, 0]
        elif target.shape[2] == 1:
            target = target[:, :, 0]
        else:
            raise ValueError(f"Expected first label to be 2D or single-frame 3D, got shape {target.shape}")
    if target.ndim != 2:
        raise ValueError(f"Expected first label to be 2D, got shape {target.shape}")
    if target.shape != frames.shape[:2]:
        raise ValueError(f"Frame/target shape mismatch: frames {frames.shape}, target {target.shape}")
    return (target > 0).astype(np.uint8)


def _output_path(frame_path: Path) -> Path:
    output_dir = OUTPUT_DIR / "images" / OUTPUT_INTERFACE
    return output_dir / frame_path.name


def main() -> None:
    frame_path, target_path = _find_mha_inputs(INPUT_DIR)
    frames, frame_image = read_mha(frame_path)
    target, _ = read_mha(target_path)
    frames = _normalize_frames(frames)
    target = _normalize_target(target, frames)

    frame_rate = float(_find_metadata_value(INPUT_DIR, ("frame-rate", "frame_rate"), 1.0))
    magnetic_field_strength = float(
        _find_metadata_value(INPUT_DIR, ("b-field-strength", "b_field_strength", "magnetic-field-strength"), 1.5)
    )
    scanned_region = str(_find_metadata_value(INPUT_DIR, ("scanned-region", "scanned_region"), "unknown"))

    print(f"Frames: {frame_path} shape={frames.shape} dtype={frames.dtype}")
    print(f"First label: {target_path} shape={target.shape} dtype={target.dtype}")
    print(
        "Metadata: "
        f"frame_rate={frame_rate}, "
        f"magnetic_field_strength={magnetic_field_strength}, "
        f"scanned_region={scanned_region}"
    )

    prediction = run_algorithm(
        frames=frames,
        target=target,
        frame_rate=frame_rate,
        magnetic_field_strength=magnetic_field_strength,
        scanned_region=scanned_region,
    )

    out_path = _output_path(frame_path)
    write_prediction(out_path, prediction, frame_image=frame_image)
    print(f"Saved prediction: {out_path}")


if __name__ == "__main__":
    main()
