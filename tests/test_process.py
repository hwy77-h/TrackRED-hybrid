from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import process


class GrandChallengeProcessTests(unittest.TestCase):
    def test_find_inputs_prefers_trackrad_interface_directories(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            series = root / "input" / "images" / "mri-linacs"
            target_dir = root / "input" / "images" / "mri-linac-target"
            series.mkdir(parents=True)
            target_dir.mkdir(parents=True)
            frame = series / "case.mha"
            target = target_dir / "target.mha"
            frame.write_bytes(b"placeholder")
            target.write_bytes(b"placeholder")

            old_series = process.INPUT_SERIES_DIR
            old_target = process.INPUT_TARGET_DIR
            try:
                process.INPUT_SERIES_DIR = series
                process.INPUT_TARGET_DIR = target_dir
                found_frame, found_target = process._find_mha_inputs(root / "input")
            finally:
                process.INPUT_SERIES_DIR = old_series
                process.INPUT_TARGET_DIR = old_target

            self.assertEqual(found_frame, frame)
            self.assertEqual(found_target, target)

    def test_find_inputs_fallback_prefers_images_and_first_label(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            frame = root / "images" / "trackrad-video" / "case_frames.mha"
            target = root / "images" / "trackrad-first-label" / "case_first_label.mha"
            distractor = root / "images" / "trackrad-labels" / "case_labels.mha"
            frame.parent.mkdir(parents=True)
            target.parent.mkdir(parents=True)
            distractor.parent.mkdir(parents=True)
            for path in (frame, target, distractor):
                path.write_bytes(b"placeholder")

            old_series = process.INPUT_SERIES_DIR
            old_target = process.INPUT_TARGET_DIR
            try:
                process.INPUT_SERIES_DIR = root / "missing-series"
                process.INPUT_TARGET_DIR = root / "missing-target"
                found_frame, found_target = process._find_mha_inputs(root)
            finally:
                process.INPUT_SERIES_DIR = old_series
                process.INPUT_TARGET_DIR = old_target

            self.assertEqual(found_frame, frame)
            self.assertEqual(found_target, target)

    def test_metadata_value_supports_scalar_and_value_object(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "frame-rate.json").write_text("12.5", encoding="utf-8")
            region_dir = root / "scanned-region"
            region_dir.mkdir()
            (region_dir / "value.json").write_text(json.dumps({"value": "thorax"}), encoding="utf-8")

            self.assertEqual(process._find_metadata_value(root, ("frame-rate",), 1.0), 12.5)
            self.assertEqual(process._find_metadata_value(root, ("scanned-region",), "unknown"), "thorax")
            self.assertEqual(process._find_metadata_value(root, ("missing",), "fallback"), "fallback")

    def test_normalize_target_accepts_single_frame_stack(self):
        frames = np.zeros((8, 9, 3), dtype=np.float32)
        target = np.zeros((8, 9, 1), dtype=np.uint8)
        target[2:4, 3:5, 0] = 7

        normalized = process._normalize_target(target, frames)

        self.assertEqual(normalized.shape, (8, 9))
        self.assertEqual(normalized.dtype, np.uint8)
        self.assertEqual(int(normalized.sum()), 4)

    def test_output_path_uses_trackrad_interface(self):
        old_output = process.OUTPUT_DIR
        try:
            process.OUTPUT_DIR = Path("/output/images/mri-linac-series-targets")
            out_path = process._output_path()
        finally:
            process.OUTPUT_DIR = old_output

        self.assertEqual(out_path.as_posix(), "/output/images/mri-linac-series-targets/output.mha")


if __name__ == "__main__":
    unittest.main()
