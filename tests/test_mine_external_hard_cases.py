from __future__ import annotations

import csv
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

import numpy as np
from PIL import Image

from mine_external_hard_cases import mine_hard_cases
from zerotune.external_datasets import ExternalFrame, ExternalVideoCase, write_manifest


def square(x: int, y: int, size: int = 8, shape: tuple[int, int] = (32, 32)) -> np.ndarray:
    mask = np.zeros(shape, dtype=np.uint8)
    mask[y : y + size, x : x + size] = 1
    return mask


def write_case(root: Path, patient: str, primary_shift: int) -> ExternalVideoCase:
    case_root = root / patient
    case_root.mkdir(parents=True)
    frames = []
    for frame_idx in range(3):
        image_path = case_root / f"{frame_idx:04d}.png"
        label_path = case_root / f"{frame_idx:04d}_mask.png"
        Image.fromarray(np.zeros((32, 32), dtype=np.uint8)).save(image_path)
        Image.fromarray(square(8, 8) * 255).save(label_path)
        frames.append(ExternalFrame(frame_idx, image_path, label_path))
    case = ExternalVideoCase(
        dataset="camus",
        patient_id=patient,
        video_id=f"{patient}_2CH",
        object_class="lv",
        frames=tuple(frames),
        split="test",
        pixel_spacing=(1.0, 1.0),
    )
    pred_root = root / "predictions"
    slug = Path("camus") / patient / f"{patient}_2CH" / "lv.npz"
    for method, shift in (("medsam2", primary_shift), ("sam2", 0)):
        path = pred_root / method / slug
        path.parent.mkdir(parents=True, exist_ok=True)
        masks = np.stack([square(8 + shift, 8) for _ in range(3)])
        np.savez_compressed(path, masks=masks)
    return case


class MineHardCasesTests(unittest.TestCase):
    def test_ranks_low_dice_case_first(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            easy = write_case(root, "patient0001", primary_shift=0)
            hard = write_case(root, "patient0002", primary_shift=12)
            manifest = root / "manifest.csv"
            write_manifest([easy, hard], manifest)
            output = root / "hard_cases.csv"

            mine_hard_cases(
                Namespace(
                    manifest=manifest,
                    predictions_root=root / "predictions",
                    primary_method="medsam2",
                    assistant_method="sam2",
                    split="test",
                    classes=None,
                    top_k=None,
                    output=output,
                    include_prompt_frame=False,
                    allow_missing=False,
                )
            )

            with output.open("r", encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual([row["patient_id"] for row in rows], ["patient0002", "patient0001"])
            self.assertIn("low_worst_10pct", rows[0]["hardness_reasons"])
            self.assertEqual(rows[1]["hardness_reasons"], "stable")


if __name__ == "__main__":
    unittest.main()
