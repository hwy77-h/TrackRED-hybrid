from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import SimpleITK as sitk

from prepare_camus import prepare_camus
from zerotune.external_datasets import read_manifest, validate_patient_isolation


class PrepareCamusTests(unittest.TestCase):
    def test_dense_sequence_conversion_preserves_official_split_and_classes(self):
        ascii_temp_root = Path("G:/MedSAM2-research")
        temp_parent = ascii_temp_root if ascii_temp_root.is_dir() else None
        with tempfile.TemporaryDirectory(dir=temp_parent) as directory:
            root = Path(directory)
            nifti = root / "database_nifti"
            split = root / "database_split"
            split.mkdir(parents=True)
            patients = {"train": "patient0001", "val": "patient0002", "test": "patient0003"}
            filenames = {
                "train": "subgroup_training.txt",
                "val": "subgroup_validation.txt",
                "test": "subgroup_testing.txt",
            }
            for name, patient in patients.items():
                (split / filenames[name]).write_text(patient + "\n", encoding="utf-8")
                patient_root = nifti / patient
                patient_root.mkdir(parents=True)
                images = np.arange(3 * 12 * 16, dtype=np.float32).reshape(3, 12, 16) % 256
                labels = np.zeros((3, 12, 16), dtype=np.uint8)
                labels[:, 2:6, 2:6] = 1
                labels[:, 6:9, 2:7] = 2
                labels[:, 2:5, 9:13] = 3
                image = sitk.GetImageFromArray(images)
                image.SetSpacing((0.4, 0.5, 1.0))
                label = sitk.GetImageFromArray(labels)
                for view in ("2CH", "4CH"):
                    sitk.WriteImage(image, str(patient_root / f"{patient}_{view}_half_sequence.nii.gz"))
                    sitk.WriteImage(label, str(patient_root / f"{patient}_{view}_half_sequence_gt.nii.gz"))

            manifest = root / "manifest.csv"
            cases = prepare_camus(root, root / "prepared", manifest)
            loaded = read_manifest(manifest, require_files=True)

            self.assertEqual(len(cases), 18)
            self.assertEqual(len(loaded), 18)
            self.assertEqual({case.split for case in loaded}, {"train", "val", "test"})
            self.assertEqual({case.object_class for case in loaded}, {"lv", "myocardium", "la"})
            self.assertTrue(all(len(case.frames) == 3 for case in loaded))
            self.assertTrue(all(np.allclose(case.pixel_spacing, (0.4, 0.5)) for case in loaded))
            validate_patient_isolation(loaded)


if __name__ == "__main__":
    unittest.main()
