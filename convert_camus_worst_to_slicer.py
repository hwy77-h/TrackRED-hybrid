from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import SimpleITK as sitk

CASES = [
    ("patient0189", "4CH", "myocardium"),
    ("patient0191", "4CH", "myocardium"),
    ("patient0194", "2CH", "lv"),
]
CLASS_VALUE = {"lv": 1, "myocardium": 2, "la": 3}
METHODS = ["medsam2", "hybrid_selective_memory075", "hybrid_motion_yellow075"]
CAMUS_ROOT = Path(r"G:\MedSAM2-research\data\CAMUS\database_nifti")
PRED_ROOT = Path(r"G:\MedSAM2-research\predictions_hard3_all_classes")
OUT_ROOT = Path(r"G:\MedSAM2-research\slicer_visual_3d")


def case_slug(patient: str, view: str, obj: str) -> Path:
    return Path("camus") / patient / f"{patient}_{view}" / f"{obj}.npz"


def sitk_from_prediction(mask_tyx: np.ndarray, reference: sitk.Image) -> sitk.Image:
    arr = (mask_tyx > 0).astype(np.uint8)
    # SimpleITK array convention is [z, y, x]. Predictions are [frame, y, x].
    img = sitk.GetImageFromArray(arr)
    img.CopyInformation(reference)
    return img


def main() -> None:
    manifest = []
    for patient, view, obj in CASES:
        src_dir = CAMUS_ROOT / patient
        image_path = src_dir / f"{patient}_{view}_half_sequence.nii.gz"
        gt_path = src_dir / f"{patient}_{view}_half_sequence_gt.nii.gz"
        out_dir = OUT_ROOT / f"{patient}_{view}_{obj}"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_image = out_dir / "image_half_sequence.nii.gz"
        shutil.copy2(image_path, out_image)
        ref = sitk.ReadImage(str(image_path))
        gt_img = sitk.ReadImage(str(gt_path))
        gt_arr = sitk.GetArrayFromImage(gt_img)
        gt_bin = (gt_arr == CLASS_VALUE[obj]).astype(np.uint8)
        gt_out = sitk.GetImageFromArray(gt_bin)
        gt_out.CopyInformation(ref)
        sitk.WriteImage(gt_out, str(out_dir / f"gt_{obj}.nii.gz"))
        written = [str(out_image), str(out_dir / f"gt_{obj}.nii.gz")]
        for method in METHODS:
            pred_path = PRED_ROOT / method / case_slug(patient, view, obj)
            if not pred_path.exists():
                continue
            pred = np.load(pred_path)["masks"]
            pred_img = sitk_from_prediction(pred, ref)
            pred_out = out_dir / f"{method}_{obj}.nii.gz"
            sitk.WriteImage(pred_img, str(pred_out))
            written.append(str(pred_out))
        readme = out_dir / "README_view_in_3D_Slicer.md"
        readme.write_text(
            "# View in 3D Slicer\n\n"
            "Open `image_half_sequence.nii.gz` as Volume. Open the `gt_*.nii.gz` and method `*.nii.gz` files as LabelMapVolume or Segmentation.\n\n"
            "Suggested colors: GT green, MedSAM2 red, Hybrid blue. The z axis is CAMUS frame/time, not true anatomical depth.\n",
            encoding="utf-8",
        )
        written.append(str(readme))
        manifest.append({"patient": patient, "view": view, "object": obj, "output_dir": str(out_dir), "files": written})
    (OUT_ROOT / "visual_3d_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print("SUMMARY converted_cases=%d output_root=%s" % (len(manifest), OUT_ROOT))


if __name__ == "__main__":
    main()

