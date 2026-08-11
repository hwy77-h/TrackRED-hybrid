from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from zerotune.external_datasets import (
    ExternalFrame,
    ExternalVideoCase,
    assign_patient_splits,
    read_manifest,
    validate_causal_prompt,
    validate_patient_isolation,
    write_manifest,
)


def make_case(patient: str, video: str, split: str = "") -> ExternalVideoCase:
    return ExternalVideoCase(
        dataset="camus",
        patient_id=patient,
        video_id=video,
        object_class="lv",
        split=split,
        frames=(
            ExternalFrame(0, Path(f"{video}_000.png"), Path(f"{video}_000_mask.png")),
            ExternalFrame(1, Path(f"{video}_001.png"), None),
            ExternalFrame(2, Path(f"{video}_002.png"), Path(f"{video}_002_mask.png")),
        ),
    )


class ExternalDatasetTests(unittest.TestCase):
    def test_patient_split_is_deterministic_and_isolated(self):
        cases = [make_case("p1", "v1"), make_case("p1", "v2"), make_case("p2", "v3")]
        first = assign_patient_splits(cases)
        second = assign_patient_splits(cases)
        self.assertEqual([case.split for case in first], [case.split for case in second])
        self.assertEqual(first[0].split, first[1].split)
        validate_patient_isolation(first)

    def test_conflicting_official_split_is_rejected(self):
        cases = [make_case("p1", "v1", "train"), make_case("p1", "v2", "test")]
        with self.assertRaisesRegex(ValueError, "multiple splits"):
            assign_patient_splits(cases)

    def test_manifest_round_trip_preserves_sparse_annotations(self):
        cases = assign_patient_splits([make_case("p1", "v1")])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "manifest.csv"
            write_manifest(cases, path)
            loaded = read_manifest(path)
        self.assertEqual(loaded, cases)
        self.assertEqual(loaded[0].annotated_frame_indices, (0, 2))

    def test_causal_prompt_requires_later_annotation(self):
        case = make_case("p1", "v1")
        validate_causal_prompt(case, 0)
        with self.assertRaisesRegex(ValueError, "after the prompt"):
            validate_causal_prompt(case, 2)


if __name__ == "__main__":
    unittest.main()

