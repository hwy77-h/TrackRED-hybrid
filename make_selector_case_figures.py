from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from medsam2_external_eval import _case_slug
from zerotune.external_datasets import read_manifest


KEY = ("dataset", "patient_id", "video_id", "object_class", "frame_idx")


def _read_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _key(row: dict) -> tuple[str, str, str, str, int]:
    return (
        row["dataset"],
        row["patient_id"],
        row["video_id"],
        row["object_class"],
        int(row["frame_idx"]),
    )


def _load_image(path: Path) -> Image.Image:
    return Image.open(path).convert("RGB")


def _load_mask(path: Path) -> np.ndarray:
    return (np.asarray(Image.open(path).convert("L")) > 0).astype(np.uint8)


def _load_prediction(root: Path, method: str, case) -> np.ndarray:
    path = root / method / _case_slug(case)
    with np.load(path) as data:
        return (data["masks"] > 0).astype(np.uint8)


def _boundary(mask: np.ndarray) -> np.ndarray:
    mask = mask > 0
    padded = np.pad(mask, 1, mode="constant", constant_values=False)
    eroded = (
        padded[1:-1, 1:-1]
        & padded[:-2, 1:-1]
        & padded[2:, 1:-1]
        & padded[1:-1, :-2]
        & padded[1:-1, 2:]
    )
    return mask & ~eroded


def _overlay(base: Image.Image, gt: np.ndarray, medsam2: np.ndarray, hybrid: np.ndarray) -> Image.Image:
    out = base.copy()
    pixels = out.load()
    colors = {
        "gt": (0, 255, 0),
        "medsam2": (255, 0, 0),
        "hybrid": (0, 160, 255),
    }
    for mask, color in ((_boundary(gt), colors["gt"]), (_boundary(medsam2), colors["medsam2"]), (_boundary(hybrid), colors["hybrid"])):
        ys, xs = np.where(mask)
        for y, x in zip(ys, xs):
            pixels[int(x), int(y)] = color
    return out


def _label_panel(image: Image.Image, text: str) -> Image.Image:
    pad = 26
    out = Image.new("RGB", (image.width, image.height + pad), (255, 255, 255))
    out.paste(image, (0, pad))
    draw = ImageDraw.Draw(out)
    draw.text((4, 5), text, fill=(0, 0, 0), font=ImageFont.load_default())
    return out


def _concat(images: list[Image.Image]) -> Image.Image:
    width = sum(img.width for img in images)
    height = max(img.height for img in images)
    out = Image.new("RGB", (width, height), (255, 255, 255))
    x = 0
    for img in images:
        out.paste(img, (x, 0))
        x += img.width
    return out


def _select_examples(rows: list[dict], n_each: int) -> list[dict]:
    sorted_rows = sorted(rows, key=lambda row: float(row["dice_delta"]))
    bad = sorted_rows[:n_each]
    good = list(reversed(sorted_rows[-n_each:]))
    selected = []
    seen = set()
    for row in bad + good:
        k = _key(row)
        if k not in seen:
            selected.append(row)
            seen.add(k)
    return selected


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--replacements", required=True)
    parser.add_argument("--predictions-root", required=True)
    parser.add_argument("--baseline-method", default="medsam2")
    parser.add_argument("--method", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--n-each", type=int, default=3)
    args = parser.parse_args()

    cases = {(
        case.dataset,
        case.patient_id,
        case.video_id,
        case.object_class,
    ): case for case in read_manifest(args.manifest, require_files=True)}
    rows = _select_examples(_read_csv(Path(args.replacements)), args.n_each)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    root = Path(args.predictions_root)

    written = []
    cache: dict[tuple[str, str, str, str], tuple[np.ndarray, np.ndarray]] = {}
    for row in rows:
        case_key = (row["dataset"], row["patient_id"], row["video_id"], row["object_class"])
        case = cases[case_key]
        if case_key not in cache:
            cache[case_key] = (
                _load_prediction(root, args.baseline_method, case),
                _load_prediction(root, args.method, case),
            )
        baseline_pred, method_pred = cache[case_key]
        position = next(i for i, frame in enumerate(case.frames) if frame.frame_idx == int(row["frame_idx"]))
        frame = case.frames[position]
        if frame.label_path is None:
            continue
        image = _load_image(frame.frame_path)
        gt = _load_mask(frame.label_path)
        medsam2 = baseline_pred[position]
        hybrid = method_pred[position]
        overlay = _overlay(image, gt, medsam2, hybrid)
        panel = _concat([
            _label_panel(image, "image"),
            _label_panel(overlay, "GT green | MedSAM2 red | Hybrid blue"),
        ])
        delta = float(row["dice_delta"])
        name = (
            f"{row['patient_id']}_{row['video_id']}_{row['object_class']}_"
            f"f{int(row['frame_idx']):04d}_delta_{delta:+.3f}.png"
        )
        panel.save(out_dir / name)
        written.append(name)
    print(f"SUMMARY wrote={len(written)} output_dir={out_dir}")


if __name__ == "__main__":
    main()
