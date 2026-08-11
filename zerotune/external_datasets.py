from __future__ import annotations

import csv
import hashlib
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Iterable


MANIFEST_FIELDS = (
    "dataset",
    "patient_id",
    "video_id",
    "frame_idx",
    "frame_path",
    "label_path",
    "object_class",
    "split",
    "pixel_spacing_x",
    "pixel_spacing_y",
)


@dataclass(frozen=True)
class ExternalFrame:
    frame_idx: int
    frame_path: Path
    label_path: Path | None = None


@dataclass(frozen=True)
class ExternalVideoCase:
    dataset: str
    patient_id: str
    video_id: str
    object_class: str
    frames: tuple[ExternalFrame, ...]
    split: str = ""
    pixel_spacing: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        if not self.dataset or not self.patient_id or not self.video_id or not self.object_class:
            raise ValueError("dataset, patient_id, video_id and object_class are required")
        indices = [frame.frame_idx for frame in self.frames]
        if not indices:
            raise ValueError("a video case must contain at least one frame")
        if indices != sorted(indices) or len(indices) != len(set(indices)):
            raise ValueError("frame indices must be unique and sorted")

    @property
    def annotated_frame_indices(self) -> tuple[int, ...]:
        return tuple(frame.frame_idx for frame in self.frames if frame.label_path is not None)


def _split_for_patient(patient_id: str, seed: int) -> str:
    digest = hashlib.sha256(f"{seed}:{patient_id}".encode("utf-8")).digest()
    bucket = int.from_bytes(digest[:8], "big") / float(2**64)
    if bucket < 0.60:
        return "train"
    if bucket < 0.80:
        return "val"
    return "test"


def assign_patient_splits(
    cases: Iterable[ExternalVideoCase],
    seed: int = 20260721,
    preserve_existing: bool = True,
) -> list[ExternalVideoCase]:
    cases = list(cases)
    patient_splits: dict[str, str] = {}
    for case in cases:
        if preserve_existing and case.split:
            previous = patient_splits.setdefault(case.patient_id, case.split)
            if previous != case.split:
                raise ValueError(f"patient {case.patient_id!r} appears in multiple splits")
    result = []
    for case in cases:
        split = patient_splits.get(case.patient_id) or _split_for_patient(case.patient_id, seed)
        patient_splits[case.patient_id] = split
        result.append(replace(case, split=split))
    validate_patient_isolation(result)
    return result


def validate_patient_isolation(cases: Iterable[ExternalVideoCase]) -> None:
    seen: dict[tuple[str, str], str] = {}
    for case in cases:
        if case.split not in {"train", "val", "test"}:
            raise ValueError(f"invalid split {case.split!r}")
        key = (case.dataset, case.patient_id)
        prior = seen.setdefault(key, case.split)
        if prior != case.split:
            raise ValueError(f"patient leakage for {case.dataset}/{case.patient_id}")


def read_manifest(path: str | Path, require_files: bool = False) -> list[ExternalVideoCase]:
    path = Path(path)
    grouped: dict[tuple[str, str, str, str], list[ExternalFrame]] = {}
    metadata: dict[tuple[str, str, str, str], tuple[str, tuple[float, float] | None]] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = set(MANIFEST_FIELDS) - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"manifest is missing fields: {sorted(missing)}")
        for row in reader:
            key = (row["dataset"], row["patient_id"], row["video_id"], row["object_class"])
            frame_path = Path(row["frame_path"])
            label_path = Path(row["label_path"]) if row["label_path"] else None
            if require_files:
                if not frame_path.is_file():
                    raise FileNotFoundError(frame_path)
                if label_path is not None and not label_path.is_file():
                    raise FileNotFoundError(label_path)
            spacing = None
            if row["pixel_spacing_x"] and row["pixel_spacing_y"]:
                spacing = (float(row["pixel_spacing_x"]), float(row["pixel_spacing_y"]))
            grouped.setdefault(key, []).append(
                ExternalFrame(int(row["frame_idx"]), frame_path, label_path)
            )
            value = (row["split"], spacing)
            if key in metadata and metadata[key] != value:
                raise ValueError(f"inconsistent case metadata for {key}")
            metadata[key] = value
    cases = []
    for key, frames in grouped.items():
        dataset, patient_id, video_id, object_class = key
        split, spacing = metadata[key]
        cases.append(
            ExternalVideoCase(
                dataset=dataset,
                patient_id=patient_id,
                video_id=video_id,
                object_class=object_class,
                frames=tuple(sorted(frames, key=lambda item: item.frame_idx)),
                split=split,
                pixel_spacing=spacing,
            )
        )
    return sorted(cases, key=lambda case: (case.dataset, case.patient_id, case.video_id, case.object_class))


def write_manifest(cases: Iterable[ExternalVideoCase], path: str | Path) -> None:
    cases = list(cases)
    validate_patient_isolation(cases)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        for case in cases:
            sx, sy = case.pixel_spacing or ("", "")
            for frame in case.frames:
                writer.writerow(
                    {
                        "dataset": case.dataset,
                        "patient_id": case.patient_id,
                        "video_id": case.video_id,
                        "frame_idx": frame.frame_idx,
                        "frame_path": str(frame.frame_path),
                        "label_path": "" if frame.label_path is None else str(frame.label_path),
                        "object_class": case.object_class,
                        "split": case.split,
                        "pixel_spacing_x": sx,
                        "pixel_spacing_y": sy,
                    }
                )


def validate_causal_prompt(case: ExternalVideoCase, prompt_frame_idx: int) -> None:
    annotated = case.annotated_frame_indices
    if prompt_frame_idx not in annotated:
        raise ValueError("prompt frame must have a ground-truth annotation")
    later = [index for index in annotated if index > prompt_frame_idx]
    if not later:
        raise ValueError("causal evaluation requires an annotated frame after the prompt")

