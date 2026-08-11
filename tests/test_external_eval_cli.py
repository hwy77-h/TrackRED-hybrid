from __future__ import annotations

import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

import numpy as np
from PIL import Image

from medsam2_external_eval import _case_slug, command_calibrate, command_evaluate, command_infer, command_report
from zerotune.external_datasets import ExternalFrame, ExternalVideoCase, write_manifest


def fake_runner(case, prompt_frame_idx, args):
    shape = np.asarray(Image.open(case.frames[0].frame_path)).shape
    return {"masks": np.zeros((len(case.frames), *shape), dtype=np.uint8)}


class ExternalEvalCliTests(unittest.TestCase):
    def test_cached_prediction_calibration_evaluation_and_report(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            frames = []
            masks = []
            for index, offset in enumerate((0, 1, 2)):
                image_path = root / f"frame_{index}.png"
                label_path = root / f"label_{index}.png"
                Image.fromarray(np.zeros((32, 32), dtype=np.uint8)).save(image_path)
                mask = np.zeros((32, 32), dtype=np.uint8)
                mask[8:20, 8 + offset : 20 + offset] = 1
                Image.fromarray(mask * 255).save(label_path)
                frames.append(ExternalFrame(index, image_path, label_path))
                masks.append(mask)
            case = ExternalVideoCase(
                dataset="camus", patient_id="p1", video_id="v1", object_class="lv",
                frames=tuple(frames), split="val",
            )
            manifest = root / "manifest.csv"
            write_manifest([case], manifest)
            predictions = root / "predictions"
            for method in ("medsam2", "sam2"):
                path = predictions / method / _case_slug(case)
                path.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(path, masks=np.asarray(masks))

            calibration = root / "calibration"
            command_calibrate(Namespace(
                manifest=str(manifest), predictions_root=str(predictions),
                primary_method="medsam2", assistant_method="sam2",
                output_dir=str(calibration), split="val",
            ))
            self.assertTrue((calibration / "frozen_gate_config.json").is_file())

            results = root / "results"
            command_evaluate(Namespace(
                manifest=str(manifest), predictions_root=str(predictions),
                method="medsam2", output_dir=str(results), split="val", allow_missing=False,
            ))
            self.assertTrue((results / "frame_metrics.csv").is_file())
            self.assertTrue((results / "summary_by_dataset.csv").is_file())

            report = root / "report.md"
            command_report(Namespace(frame_metrics=str(results / "frame_metrics.csv"), output=str(report)))
            self.assertIn("Mean Dice", report.read_text(encoding="utf-8"))

    def test_infer_writes_split_specific_manifests(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            frames = []
            for index in range(2):
                image_path = root / f"infer_frame_{index}.png"
                label_path = root / f"infer_label_{index}.png"
                Image.fromarray(np.zeros((16, 16), dtype=np.uint8)).save(image_path)
                label = np.zeros((16, 16), dtype=np.uint8)
                label[4:12, 4:12] = 255
                Image.fromarray(label).save(label_path)
                frames.append(ExternalFrame(index, image_path, label_path))
            case = ExternalVideoCase(
                dataset="camus", patient_id="p2", video_id="v2", object_class="lv",
                frames=tuple(frames), split="val",
            )
            manifest = root / "manifest.csv"
            write_manifest([case], manifest)
            output = root / "predictions"
            command_infer(Namespace(
                manifest=str(manifest),
                runner=f"{__name__}:fake_runner",
                output_dir=str(output),
                method="fake",
                split="val",
                require_future_label=True,
                seed=20260721,
            ))
            method_dir = output / "fake"
            self.assertTrue((method_dir / "run_manifest.val.json").is_file())
            self.assertTrue((method_dir / "gate_events.val.csv").is_file())


if __name__ == "__main__":
    unittest.main()

