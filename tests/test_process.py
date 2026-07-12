from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import process


class GrandChallengeProcessTests(unittest.TestCase):
    def test_find_inputs_prefers_images_and_first_label(self):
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

            found_frame, found_target = process._find_mha_inputs(root)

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

    def test_output_path_uses_grand_challenge_interface(self):
        frame_path = Path("/input/images/trackrad-video/abc.mha")
        out_path = process._output_path(frame_path)

        self.assertEqual(out_path.as_posix(), "/output/images/trackrad-tracking/abc.mha")


if __name__ == "__main__":
    unittest.main()
