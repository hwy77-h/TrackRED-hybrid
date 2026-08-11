from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from medsam2_external_eval import _case_slug
from zerotune.external_datasets import read_manifest
from zerotune.metrics import binary_dice


MANIFEST = Path("manifests/camus_pilot10_hard3_all_classes.csv")
PRED_ROOT = Path(r"G:\MedSAM2-research\predictions_hard3_all_classes")
OUT_ROOT = Path("reports/visual_overlays_gated_lv_ring")
CASES = [
    ("patient0189", "patient0189_4CH", "myocardium"),
    ("patient0189", "patient0189_2CH", "myocardium"),
    ("patient0191", "patient0191_4CH", "myocardium"),
    ("patient0194", "patient0194_2CH", "lv"),
]
METHODS = [
    ("medsam2", "MedSAM2", (255, 40, 40)),
    ("hybrid_selective_memory075", "Hybrid selective", (30, 160, 255)),
    ("hybrid_motion_yellow075", "Old Hybrid", (255, 170, 0)),
    ("medsam2_repair_myo_gated_ring050_a060_area106", "Gated LV-ring", (255, 0, 255)),
]


def load_mask(path: Path) -> np.ndarray:
    arr = np.asarray(Image.open(path).convert("L"))
    return (arr > 0).astype(np.uint8)


def load_prediction(method: str, case) -> np.ndarray:
    with np.load(PRED_ROOT / method / _case_slug(case)) as data:
        return (data["masks"] > 0).astype(np.uint8)


def boundary(mask: np.ndarray) -> np.ndarray:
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


def draw_boundary(image: Image.Image, mask: np.ndarray, color: tuple[int, int, int], width: int = 2) -> None:
    pixels = image.load()
    edge = boundary(mask)
    if width > 1:
        edge = np.logical_or.reduce([
            np.roll(np.roll(edge, dy, axis=0), dx, axis=1)
            for dy in range(-width + 1, width)
            for dx in range(-width + 1, width)
        ])
    ys, xs = np.where(edge)
    for y, x in zip(ys, xs):
        if 0 <= x < image.width and 0 <= y < image.height:
            pixels[int(x), int(y)] = color


def label_panel(image: Image.Image, lines: list[str]) -> Image.Image:
    pad = 72
    out = Image.new("RGB", (image.width, image.height + pad), (255, 255, 255))
    out.paste(image, (0, pad))
    draw = ImageDraw.Draw(out)
    font = ImageFont.load_default()
    y = 5
    for line in lines:
        draw.text((6, y), line, fill=(0, 0, 0), font=font)
        y += 16
    return out


def concat_h(images: list[Image.Image]) -> Image.Image:
    w = sum(im.width for im in images)
    h = max(im.height for im in images)
    out = Image.new("RGB", (w, h), (255, 255, 255))
    x = 0
    for im in images:
        out.paste(im, (x, 0))
        x += im.width
    return out


def resize_for_gif(image: Image.Image, max_width: int = 900) -> Image.Image:
    if image.width <= max_width:
        return image
    scale = max_width / image.width
    return image.resize((max_width, int(image.height * scale)), Image.Resampling.BILINEAR)


def make_case_outputs(case, out_dir: Path) -> dict:
    predictions = {method: load_prediction(method, case) for method, _, _ in METHODS}
    frames = []
    worst_rows = []
    for position, frame in enumerate(case.frames):
        image = Image.open(frame.frame_path).convert("RGB")
        gt = load_mask(frame.label_path)
        overlay = image.copy()
        draw_boundary(overlay, gt, (0, 255, 0), width=2)
        dice_parts = []
        for method, label, color in METHODS:
            pred = predictions[method][position]
            draw_boundary(overlay, pred, color, width=1)
            dice_parts.append((method, binary_dice(pred, gt)))
        med = dict(dice_parts)["medsam2"]
        selective = dict(dice_parts)["hybrid_selective_memory075"]
        old = dict(dice_parts)["hybrid_motion_yellow075"]
        lines = [
            f"{case.patient_id} {case.video_id} {case.object_class} frame={frame.frame_idx}",
            "GT green | MedSAM2 red | Hybrid selective blue | Old Hybrid orange",
            f"Dice: MedSAM2={med:.3f} selective={selective:.3f} old={old:.3f}",
        ]
        panel = concat_h([label_panel(image, ["original"]), label_panel(overlay, lines)])
        frames.append(resize_for_gif(panel))
        worst_rows.append((med, frame.frame_idx, panel))
    gif_path = out_dir / "overlay_animation.gif"
    frames[0].save(gif_path, save_all=True, append_images=frames[1:], duration=220, loop=0)
    worst_rows.sort(key=lambda item: item[0])
    for rank, (med, frame_idx, panel) in enumerate(worst_rows[:4], start=1):
        panel.save(out_dir / f"worst{rank}_frame{frame_idx:04d}_medsam2_{med:.3f}.png")
    return {"gif": str(gif_path), "frames": len(frames), "worst_medsam2_dice": worst_rows[0][0]}


def main() -> None:
    all_cases = read_manifest(MANIFEST, require_files=True)
    by_key = {(case.patient_id, case.video_id, case.object_class): case for case in all_cases}
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    rows = []
    for key in CASES:
        case = by_key[key]
        out_dir = OUT_ROOT / "_".join(key)
        out_dir.mkdir(parents=True, exist_ok=True)
        result = make_case_outputs(case, out_dir)
        rows.append({"case": "_".join(key), **result})
    with (OUT_ROOT / "overlay_manifest.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"SUMMARY wrote_cases={len(rows)} output_root={OUT_ROOT}")


if __name__ == "__main__":
    main()



