from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from medsam2_external_eval import _case_slug
from zerotune.external_datasets import read_manifest
from zerotune.metrics import binary_dice


MANIFEST = Path("manifests/camus_pilot10_all_classes.csv")
PRED_ROOT = Path(r"G:\MedSAM2-research\predictions_pilot10")
OUT_ROOT = Path("reports/visual_overlays_pilot10_gated_lv_ring")
CASES = [
    ("patient0197", "patient0197_4CH", "myocardium"),
    ("patient0189", "patient0189_4CH", "myocardium"),
]
METHODS = [
    ("medsam2", "MedSAM2", (255, 40, 40)),
    ("medsam2_repair_myo_gated_ring050_a060_area106", "Gated LV-ring", (255, 0, 255)),
]


def load_mask(path: Path) -> np.ndarray:
    return (np.asarray(Image.open(path).convert("L")) > 0).astype(np.uint8)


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
    pad = 64
    out = Image.new("RGB", (image.width, image.height + pad), (255, 255, 255))
    out.paste(image, (0, pad))
    draw = ImageDraw.Draw(out)
    font = ImageFont.load_default()
    for i, line in enumerate(lines):
        draw.text((6, 5 + 16 * i), line, fill=(0, 0, 0), font=font)
    return out


def concat_h(images: list[Image.Image]) -> Image.Image:
    out = Image.new("RGB", (sum(im.width for im in images), max(im.height for im in images)), (255, 255, 255))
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


def make_case(case, out_dir: Path) -> dict:
    preds = {method: load_prediction(method, case) for method, _, _ in METHODS}
    frames = []
    ranked = []
    for position, frame in enumerate(case.frames):
        image = Image.open(frame.frame_path).convert("RGB")
        gt = load_mask(frame.label_path)
        overlay = image.copy()
        draw_boundary(overlay, gt, (0, 255, 0), width=2)
        dices = {}
        for method, _, color in METHODS:
            draw_boundary(overlay, preds[method][position], color, width=1)
            dices[method] = binary_dice(preds[method][position], gt)
        delta = dices["medsam2_repair_myo_gated_ring050_a060_area106"] - dices["medsam2"]
        panel = concat_h([
            label_panel(image, ["original"]),
            label_panel(overlay, [
                f"{case.patient_id} {case.video_id} {case.object_class} frame={frame.frame_idx}",
                "GT green | MedSAM2 red | Gated LV-ring purple",
                f"Dice: MedSAM2={dices['medsam2']:.3f} gated={dices['medsam2_repair_myo_gated_ring050_a060_area106']:.3f} delta={delta:+.3f}",
            ]),
        ])
        frames.append(resize_for_gif(panel))
        ranked.append((delta, frame.frame_idx, panel))
    frames[0].save(out_dir / "overlay_animation.gif", save_all=True, append_images=frames[1:], duration=220, loop=0)
    for rank, (delta, frame_idx, panel) in enumerate(sorted(ranked, reverse=True)[:5], start=1):
        panel.save(out_dir / f"best{rank}_frame{frame_idx:04d}_delta_{delta:+.3f}.png")
    return {"case": f"{case.patient_id}_{case.video_id}_{case.object_class}", "frames": len(frames)}


def main() -> None:
    cases = {
        (case.patient_id, case.video_id, case.object_class): case
        for case in read_manifest(MANIFEST, require_files=True)
        if case.split == "test"
    }
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    rows = []
    for key in CASES:
        out_dir = OUT_ROOT / "_".join(key)
        out_dir.mkdir(parents=True, exist_ok=True)
        rows.append(make_case(cases[key], out_dir))
    with (OUT_ROOT / "overlay_manifest.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"SUMMARY wrote_cases={len(rows)} output_root={OUT_ROOT}")


if __name__ == "__main__":
    main()
