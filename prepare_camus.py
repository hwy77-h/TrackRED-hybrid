from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from PIL import Image

from zerotune.external_datasets import ExternalFrame, ExternalVideoCase, write_manifest


CLASS_LABELS = {"lv": 1, "myocardium": 2, "la": 3}
SPLIT_FILES = {
    "train": "subgroup_training.txt",
    "val": "subgroup_validation.txt",
    "test": "subgroup_testing.txt",
}


def read_official_splits(split_root: Path) -> dict[str, list[str]]:
    result = {}
    for split, filename in SPLIT_FILES.items():
        path = split_root / filename
        if not path.is_file():
            raise FileNotFoundError(path)
        result[split] = [line.strip() for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    all_patients = [patient for patients in result.values() for patient in patients]
    if len(all_patients) != len(set(all_patients)):
        raise ValueError("CAMUS official split contains duplicate patients")
    return result


def _to_uint8(sequence: np.ndarray) -> np.ndarray:
    sequence = np.asarray(sequence)
    if sequence.min() >= 0 and sequence.max() <= 255:
        return sequence.astype(np.uint8)
    low, high = np.percentile(sequence, (0.5, 99.5))
    scaled = (np.clip(sequence, low, high) - low) / max(float(high - low), 1e-6)
    return np.rint(scaled * 255).astype(np.uint8)


def convert_case(
    nifti_root: Path,
    output_root: Path,
    patient_id: str,
    view: str,
    split: str,
    object_classes: tuple[str, ...],
) -> list[ExternalVideoCase]:
    patient_root = nifti_root / patient_id
    image_path = patient_root / f"{patient_id}_{view}_half_sequence.nii.gz"
    label_path = patient_root / f"{patient_id}_{view}_half_sequence_gt.nii.gz"
    if not image_path.is_file() or not label_path.is_file():
        raise FileNotFoundError(f"missing CAMUS half sequence for {patient_id}/{view}")

    image_itk = sitk.ReadImage(str(image_path))
    label_itk = sitk.ReadImage(str(label_path))
    images = _to_uint8(sitk.GetArrayFromImage(image_itk))
    labels = sitk.GetArrayFromImage(label_itk).astype(np.uint8)
    if images.shape != labels.shape or images.ndim != 3:
        raise ValueError(f"invalid CAMUS shapes for {patient_id}/{view}: {images.shape}, {labels.shape}")
    unknown = set(np.unique(labels).tolist()) - {0, 1, 2, 3}
    if unknown:
        raise ValueError(f"unknown CAMUS labels for {patient_id}/{view}: {sorted(unknown)}")

    case_root = output_root / patient_id / view
    image_root = case_root / "images"
    image_root.mkdir(parents=True, exist_ok=True)
    image_paths = []
    for frame_idx, frame in enumerate(images):
        destination = image_root / f"{frame_idx:04d}.png"
        Image.fromarray(frame).save(destination)
        image_paths.append(destination)

    spacing = tuple(float(value) for value in image_itk.GetSpacing()[:2])
    cases = []
    for object_class in object_classes:
        class_value = CLASS_LABELS[object_class]
        mask_root = case_root / "masks" / object_class
        mask_root.mkdir(parents=True, exist_ok=True)
        frames = []
        for frame_idx, (frame_path, label) in enumerate(zip(image_paths, labels)):
            mask_path = mask_root / f"{frame_idx:04d}.png"
            Image.fromarray(((label == class_value) * 255).astype(np.uint8)).save(mask_path)
            frames.append(ExternalFrame(frame_idx, frame_path.resolve(), mask_path.resolve()))
        cases.append(
            ExternalVideoCase(
                dataset="camus",
                patient_id=patient_id,
                video_id=f"{patient_id}_{view}",
                object_class=object_class,
                frames=tuple(frames),
                split=split,
                pixel_spacing=spacing,
            )
        )
    return cases


def prepare_camus(
    camus_root: Path,
    output_root: Path,
    manifest_path: Path,
    limit_per_split: int | None = None,
    views: tuple[str, ...] = ("2CH", "4CH"),
    object_classes: tuple[str, ...] = ("lv", "myocardium", "la"),
) -> list[ExternalVideoCase]:
    nifti_root = camus_root / "database_nifti"
    split_root = camus_root / "database_split"
    splits = read_official_splits(split_root)
    cases = []
    for split, patients in splits.items():
        selected = patients if limit_per_split is None else patients[:limit_per_split]
        for patient_id in selected:
            for view in views:
                cases.extend(convert_case(nifti_root, output_root, patient_id, view, split, object_classes))
    write_manifest(cases, manifest_path)
    return cases


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Prepare CAMUS NIfTI videos for MedSAM2 external evaluation")
    parser.add_argument("--camus-root", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--limit-per-split", type=int)
    parser.add_argument("--views", nargs="+", choices=("2CH", "4CH"), default=("2CH", "4CH"))
    parser.add_argument("--classes", nargs="+", choices=tuple(CLASS_LABELS), default=tuple(CLASS_LABELS))
    return parser


def main() -> None:
    args = build_parser().parse_args()
    cases = prepare_camus(
        Path(args.camus_root),
        Path(args.output_root),
        Path(args.manifest),
        limit_per_split=args.limit_per_split,
        views=tuple(args.views),
        object_classes=tuple(args.classes),
    )
    patients = {(case.split, case.patient_id) for case in cases}
    print(f"prepared {len(cases)} cases from {len(patients)} split-patient pairs")


if __name__ == "__main__":
    main()
