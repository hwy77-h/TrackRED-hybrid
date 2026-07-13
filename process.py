from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from model import run_algorithm
from zerotune.io_utils import read_mha, write_prediction


INPUT_DIR = Path(os.environ.get("GRAND_CHALLENGE_INPUT_DIR", "/input"))
INPUT_SERIES_DIR = Path(os.environ.get("TRACKRAD_INPUT_SERIES_DIR", "/input/images/mri-linacs"))
INPUT_TARGET_DIR = Path(os.environ.get("TRACKRAD_INPUT_TARGET_DIR", "/input/images/mri-linac-target"))
INPUT_FRAME_RATE = Path(os.environ.get("TRACKRAD_INPUT_FRAME_RATE", "/input/frame-rate.json"))
INPUT_B_FIELD = Path(os.environ.get("TRACKRAD_INPUT_B_FIELD", "/input/b-field-strength.json"))
INPUT_REGION = Path(os.environ.get("TRACKRAD_INPUT_REGION", "/input/scanned-region.json"))
OUTPUT_DIR = Path(os.environ.get("TRACKRAD_OUTPUT_DIR", "/output/images/mri-linac-series-targets"))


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


def _first_image_file(directory: Path) -> Path:
    matches = sorted(directory.glob("*.mha")) + sorted(directory.glob("*.tiff")) + sorted(directory.glob("*.tif"))
    if not matches:
        raise FileNotFoundError(f"No .mha/.tiff files found in {directory}")
    return matches[0]


def _score_frame_path(path: Path) -> tuple[int, str]:
    name = path.as_posix().lower()
    score = 0
    if "images" in name:
        score += 20
    if any(token in name for token in ("frame", "video", "image", "cine", "series", "linacs", "sequence")):
        score += 10
    if any(token in name for token in ("first_label", "first-label", "target", "label", "mask", "tracking")):
        score -= 30
    return (-score, name)


def _score_target_path(path: Path) -> tuple[int, str]:
    name = path.as_posix().lower()
    score = 0
    if any(token in name for token in ("first_label", "first-label", "target", "mask", "linac-target")):
        score += 20
    if "labels" in name and "first" not in name:
        score -= 15
    if any(token in name for token in ("frame", "video", "image", "cine", "series", "linacs", "sequence")):
        score -= 10
    return (-score, name)


def _find_mha_inputs(input_dir: Path) -> tuple[Path, Path]:
    if INPUT_SERIES_DIR.exists() and INPUT_TARGET_DIR.exists():
        return _first_image_file(INPUT_SERIES_DIR), _first_image_file(INPUT_TARGET_DIR)

    mha_files = sorted(input_dir.rglob("*.mha")) + sorted(input_dir.rglob("*.tiff")) + sorted(input_dir.rglob("*.tif"))
    if not mha_files:
        raise FileNotFoundError(f"No .mha/.tiff files found under {input_dir}")

    frame_path = sorted(mha_files, key=_score_frame_path)[0]
    target_candidates = [path for path in mha_files if path != frame_path]
    if not target_candidates:
        raise FileNotFoundError("Could not find first-label/target image beside the frame input.")
    target_path = sorted(target_candidates, key=_score_target_path)[0]
    return frame_path, target_path


def _normalize_frames(frames: np.ndarray) -> np.ndarray:
    if frames.ndim != 3:
        raise ValueError(f"Expected a 3D frame stack, got shape {frames.shape}")
    return frames


def _normalize_target(target: np.ndarray, frames: np.ndarray) -> np.ndarray:
    frame_shape = frames.shape[:2]
    if target.ndim == 2:
        mask = target
    elif target.ndim == 3 and target.shape[:2] == frame_shape:
        mask = target[:, :, 0]
    elif target.ndim == 3 and target.shape[0] == 1 and target.shape[1:] == frame_shape:
        mask = target[0, :, :]
    else:
        squeezed = np.squeeze(target)
        if squeezed.shape != frame_shape:
            raise ValueError(f"Cannot map target shape {target.shape} to frame shape {frame_shape}")
        mask = squeezed
    return (mask > 0).astype(np.uint8)


def _output_path() -> Path:
    return OUTPUT_DIR / "output.mha"


def main() -> None:
    frame_path, target_path = _find_mha_inputs(INPUT_DIR)
    frames, frame_image = read_mha(frame_path)
    target, _ = read_mha(target_path)
    frames = _normalize_frames(frames)
    target = _normalize_target(target, frames)

    frame_rate = float(_load_json_value(INPUT_FRAME_RATE, _find_metadata_value(INPUT_DIR, ("frame-rate", "frame_rate"), 1.0)))
    magnetic_field_strength = float(
        _load_json_value(
            INPUT_B_FIELD,
            _find_metadata_value(INPUT_DIR, ("b-field-strength", "b_field_strength", "magnetic-field-strength"), 1.5),
        )
    )
    scanned_region = str(
        _load_json_value(INPUT_REGION, _find_metadata_value(INPUT_DIR, ("scanned-region", "scanned_region"), "unknown"))
    )

    print(f"Input series: {frame_path}, shape={frames.shape}, dtype={frames.dtype}")
    print(f"Input target: {target_path}, shape={target.shape}, dtype={target.dtype}")
    print(
        "Metadata: "
        f"frame_rate={frame_rate}, "
        f"magnetic_field_strength={magnetic_field_strength}, "
        f"scanned_region={scanned_region}"
    )

    target_stack = target[:, :, None]
    prediction = run_algorithm(
        frames=frames,
        target=target_stack,
        frame_rate=frame_rate,
        magnetic_field_strength=magnetic_field_strength,
        scanned_region=scanned_region,
    )

    out_path = _output_path()
    write_prediction(out_path, prediction, frame_image=frame_image)
    print(f"Output saved to: {out_path}")


if __name__ == "__main__":
    main()

