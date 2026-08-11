from __future__ import annotations

import csv
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

import numpy as np
from PIL import Image

from subset_manifest_from_hard_cases import subset_manifest
from zerotune.external_datasets import ExternalFrame, ExternalVideoCase, read_manifest, write_manifest


def make_case(root: Path, patient: str, view: str, object_class: str) -> ExternalVideoCase:
    case_root = root / patient / view / object_class
    case_root.mkdir(parents=True)
    frames = []
    for frame_idx in range(2):
        image_path = case_root / f"{frame_idx:04d}.png"
        label_path = case_root / f"{frame_idx:04d}_mask.png"
        Image.fromarray(np.zeros((16, 16), dtype=np.uint8)).save(image_path)
        Image.fromarray(np.zeros((16, 16), dtype=np.uint8)).save(label_path)
        frames.append(ExternalFrame(frame_idx, image_path, label_path))
    return ExternalVideoCase(
        dataset="camus",
        patient_id=patient,
        video_id=f"{patient}_{view}",
        object_class=object_class,
        frames=tuple(frames),
        split="test",
    )


class SubsetManifestFromHardCasesTests(unittest.TestCase):
    def test_patient_scope_keeps_all_classes_for_top_patient(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cases = [
                make_case(root, "patient0001", "2CH", "lv"),
                make_case(root, "patient0001", "2CH", "la"),
                make_case(root, "patient0002", "2CH", "lv"),
            ]
            source = root / "source.csv"
            write_manifest(cases, source)
            hard = root / "hard.csv"
            with hard.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=["dataset", "patient_id", "video_id", "object_class", "hardness_score"],
                )
                writer.writeheader()
                writer.writerow({
                    "dataset": "camus",
                    "patient_id": "patient0001",
                    "video_id": "patient0001_2CH",
                    "object_class": "lv",
                    "hardness_score": 2.0,
                })
            output = root / "subset.csv"

            subset_manifest(
                Namespace(
                    source_manifest=source,
                    hard_cases=hard,
                    output=output,
                    top_k=1,
                    patient_scope=True,
                    classes=None,
                    check_files=False,
                )
            )

            selected = read_manifest(output)
            self.assertEqual({case.patient_id for case in selected}, {"patient0001"})
            self.assertEqual({case.object_class for case in selected}, {"lv", "la"})


if __name__ == "__main__":
    unittest.main()
