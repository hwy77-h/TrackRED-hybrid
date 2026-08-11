from __future__ import annotations

import csv
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

import numpy as np
from PIL import Image

from analyze_candidate_selection import analyze
from zerotune.external_datasets import ExternalFrame, ExternalVideoCase, write_manifest


def square(x: int, y: int, size: int = 8, shape: tuple[int, int] = (32, 32)) -> np.ndarray:
    mask = np.zeros(shape, dtype=np.uint8)
    mask[y : y + size, x : x + size] = 1
    return mask


class AnalyzeCandidateSelectionTests(unittest.TestCase):
    def test_reports_assistant_oracle_on_yellow_frames(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image_root = root / "images"
            image_root.mkdir()
            frames = []
            for frame_idx in range(2):
                image_path = image_root / f"{frame_idx:04d}.png"
                label_path = image_root / f"{frame_idx:04d}_mask.png"
                Image.fromarray(np.zeros((32, 32), dtype=np.uint8)).save(image_path)
                Image.fromarray(square(8, 8) * 255).save(label_path)
                frames.append(ExternalFrame(frame_idx, image_path, label_path))
            case = ExternalVideoCase(
                dataset="camus",
                patient_id="patient0001",
                video_id="patient0001_2CH",
                object_class="lv",
                frames=tuple(frames),
                split="test",
            )
            manifest = root / "manifest.csv"
            write_manifest([case], manifest)
            slug = Path("camus") / "patient0001" / "patient0001_2CH" / "lv.npz"
            primary_path = root / "predictions" / "medsam2" / slug
            assistant_path = root / "predictions" / "sam2" / slug
            primary_path.parent.mkdir(parents=True)
            assistant_path.parent.mkdir(parents=True)
            np.savez_compressed(primary_path, masks=np.stack([square(8, 8), square(14, 8)]))
            np.savez_compressed(assistant_path, masks=np.stack([square(8, 8), square(8, 8)]))
            gate_events = root / "gate_events.csv"
            with gate_events.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=["dataset", "patient_id", "video_id", "object_class", "frame_idx", "gate_state", "reason_codes"],
                )
                writer.writeheader()
                writer.writerow({
                    "dataset": "camus",
                    "patient_id": "patient0001",
                    "video_id": "patient0001_2CH",
                    "object_class": "lv",
                    "frame_idx": 1,
                    "gate_state": "yellow",
                    "reason_codes": "assistant_disagreement",
                })
            output = root / "candidate.csv"

            analyze(
                Namespace(
                    manifest=manifest,
                    predictions_root=root / "predictions",
                    primary_method="medsam2",
                    assistant_method="sam2",
                    gate_events=gate_events,
                    split="test",
                    classes=None,
                    gated_only=True,
                    include_prompt_frame=False,
                    output=output,
                )
            )

            with output.open("r", encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["oracle_source"], "sam2")
            with output.with_suffix(".summary.csv").open("r", encoding="utf-8", newline="") as handle:
                summary = list(csv.DictReader(handle))
            self.assertEqual(summary[0]["subset"], "all_selected")
            self.assertEqual(summary[1]["subset"], "yellow")


if __name__ == "__main__":
    unittest.main()
