from __future__ import annotations

import csv
import zlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_ROOT = Path(r"G:\dataset")
TRACKRAD1ST_ROOT = PROJECT_ROOT.parent / "TrackRAD-ZeroTune" / "outputs_trackrad1st_full_cuda"
HYBRID_ROOT = PROJECT_ROOT / "outputs_hybrid_trackrad1st_gate_v5"
OUT_DIR = PROJECT_ROOT / "reports" / "ismrm_2027_reliability_gated_tracking" / "figures"

SPLIT_DIRS = {
    "training": "trackrad2025_labeled_training_data",
    "testing": "trackrad2025_labeled_testing_data",
}

CASES = [
    ("training", "A_013", "thorax absence: raw hallucination suppressed"),
    ("testing", "A_018", "early absence/recovery sequence"),
    ("testing", "C_017", "fallback boundary over time"),
]

COLORS = {
    "gt": (30, 190, 80),
    "raw": (235, 60, 60),
    "hybrid": (45, 110, 245),
}

# Center frames selected from local debug analysis; each row shows a causal temporal window.
CENTER_FRAMES = {
    "A_013": 90,
    "A_018": 6,
    "C_017": 18,
}
WINDOW_OFFSETS = [-2, 0, 2]


def _case_dir(split: str, case: str) -> Path:
    return DATASET_ROOT / SPLIT_DIRS[split] / case


def _first_match(directory: Path, pattern: str) -> Path:
    matches = sorted(directory.glob(pattern))
    if not matches:
        raise FileNotFoundError(f"No {pattern} in {directory}")
    return matches[0]


def _dtype_from_element_type(element_type: str) -> np.dtype:
    mapping = {
        "MET_UCHAR": np.uint8,
        "MET_CHAR": np.int8,
        "MET_USHORT": np.uint16,
        "MET_SHORT": np.int16,
        "MET_UINT": np.uint32,
        "MET_INT": np.int32,
        "MET_FLOAT": np.float32,
        "MET_DOUBLE": np.float64,
    }
    if element_type not in mapping:
        raise ValueError(f"Unsupported MHA ElementType: {element_type}")
    return np.dtype(mapping[element_type])


def read_mha(path: Path) -> tuple[np.ndarray, dict[str, str]]:
    """Minimal MetaImage reader for LOCAL .mha files used by TrackRAD outputs."""
    path = Path(path)
    with open(path, "rb") as f:
        content = f.read()

    marker = b"ElementDataFile = LOCAL"
    marker_idx = content.find(marker)
    if marker_idx < 0:
        raise ValueError(f"Fallback reader only supports LOCAL MHA files: {path}")
    data_start = content.find(b"\n", marker_idx)
    if data_start < 0:
        raise ValueError(f"Malformed MHA header: {path}")
    data_start += 1
    header_text = content[:data_start].decode("ascii", errors="ignore")
    data = content[data_start:]

    meta: dict[str, str] = {}
    for line in header_text.splitlines():
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        meta[key.strip()] = value.strip()

    dtype = _dtype_from_element_type(meta["ElementType"])
    if meta.get("CompressedData", "False").lower() == "true":
        data = zlib.decompress(data)
    arr = np.frombuffer(data, dtype=dtype)
    dim_size = tuple(int(v) for v in meta["DimSize"].split())
    expected = int(np.prod(dim_size))
    if arr.size != expected:
        raise ValueError(f"MHA data size mismatch for {path}: got {arr.size}, expected {expected}")
    return arr.reshape(tuple(reversed(dim_size))).copy(), meta


def _as_hwt(arr: np.ndarray, n_frames: int | None = None) -> np.ndarray:
    if arr.ndim == 2:
        return arr[:, :, None]
    if arr.ndim != 3:
        raise ValueError(f"Expected 2D/3D array, got shape {arr.shape}")
    if n_frames is not None:
        if arr.shape[2] == n_frames:
            return arr
        if arr.shape[0] == n_frames:
            return np.moveaxis(arr, 0, 2)
    if arr.shape[0] < arr.shape[1] and arr.shape[0] < arr.shape[2]:
        return np.moveaxis(arr, 0, 2)
    return arr


def _normalize_frame(frame: np.ndarray) -> np.ndarray:
    values = frame[frame > 0]
    if values.size == 0:
        return np.zeros_like(frame, dtype=np.uint8)
    low, high = np.percentile(values, [0.5, 99.5])
    if high <= low:
        return np.zeros_like(frame, dtype=np.uint8)
    out = np.clip((frame.astype(np.float32) - low) / (high - low), 0, 1)
    return (out * 255).astype(np.uint8)


def _binary_edge(mask: np.ndarray) -> np.ndarray:
    m = mask.astype(bool)
    if not np.any(m):
        return m
    interior = np.zeros_like(m, dtype=bool)
    interior[1:-1, 1:-1] = (
        m[1:-1, 1:-1]
        & m[:-2, 1:-1]
        & m[2:, 1:-1]
        & m[1:-1, :-2]
        & m[1:-1, 2:]
    )
    return m & ~interior


def _overlay(base: np.ndarray, masks: list[tuple[np.ndarray, tuple[int, int, int]]]) -> Image.Image:
    rgb = np.stack([base, base, base], axis=-1).astype(np.float32)
    for mask, color in masks:
        fill = mask > 0
        edge = _binary_edge(fill)
        rgb[fill] = rgb[fill] * 0.82 + np.array(color, dtype=np.float32) * 0.18
        thick = edge.copy()
        thick[:-1, :] |= edge[1:, :]
        thick[1:, :] |= edge[:-1, :]
        thick[:, :-1] |= edge[:, 1:]
        thick[:, 1:] |= edge[:, :-1]
        rgb[thick] = np.array(color, dtype=np.float32)
    return Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8))


def _dice(a: np.ndarray, b: np.ndarray) -> float:
    aa = a.astype(bool)
    bb = b.astype(bool)
    denom = int(aa.sum()) + int(bb.sum())
    if denom == 0:
        return 1.0
    return float(2 * np.logical_and(aa, bb).sum() / denom)


def _draw_label(img: Image.Image, title: str, subtitle: str = "") -> Image.Image:
    canvas = Image.new("RGB", (img.width, img.height + 40), "white")
    canvas.paste(img, (0, 40))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("arial.ttf", 13)
        small = ImageFont.truetype("arial.ttf", 11)
    except OSError:
        font = ImageFont.load_default()
        small = ImageFont.load_default()
    draw.text((6, 4), title, fill=(20, 20, 20), font=font)
    if subtitle:
        draw.text((6, 22), subtitle, fill=(70, 70, 70), font=small)
    return canvas


def _resize(img: Image.Image, width: int = 142) -> Image.Image:
    height = int(round(img.height * width / img.width))
    return img.resize((width, height), Image.Resampling.LANCZOS)


def _mask_bbox(mask: np.ndarray, pad: int = 8) -> tuple[int, int, int, int] | None:
    ys, xs = np.where(mask > 0)
    if xs.size == 0:
        return None
    x0 = max(0, int(xs.min()) - pad)
    y0 = max(0, int(ys.min()) - pad)
    x1 = min(mask.shape[1] - 1, int(xs.max()) + pad)
    y1 = min(mask.shape[0] - 1, int(ys.max()) + pad)
    return x0, y0, x1, y1


def _draw_dashed_box(img: Image.Image, mask: np.ndarray, color: tuple[int, int, int] = (230, 20, 20)) -> Image.Image:
    box = _mask_bbox(mask)
    if box is None:
        return img
    out = img.copy()
    draw = ImageDraw.Draw(out)
    x0, y0, x1, y1 = box
    dash = 9
    gap = 5
    width = 3
    for x in range(x0, x1, dash + gap):
        draw.line([(x, y0), (min(x + dash, x1), y0)], fill=color, width=width)
        draw.line([(x, y1), (min(x + dash, x1), y1)], fill=color, width=width)
    for y in range(y0, y1, dash + gap):
        draw.line([(x0, y), (x0, min(y + dash, y1))], fill=color, width=width)
        draw.line([(x1, y), (x1, min(y + dash, y1))], fill=color, width=width)
    return out


def _draw_scaled_dashed_box(img: Image.Image, mask: np.ndarray, color: tuple[int, int, int] = (230, 20, 20)) -> Image.Image:
    box = _mask_bbox(mask, pad=10)
    if box is None:
        return img
    sx = img.width / mask.shape[1]
    sy = img.height / mask.shape[0]
    x0, y0, x1, y1 = box
    scaled = (int(x0 * sx), int(y0 * sy), int(x1 * sx), int(y1 * sy))
    out = img.copy()
    draw = ImageDraw.Draw(out)
    x0, y0, x1, y1 = scaled
    dash = 8
    gap = 4
    width = 3
    for x in range(x0, x1, dash + gap):
        draw.line([(x, y0), (min(x + dash, x1), y0)], fill=color, width=width)
        draw.line([(x, y1), (min(x + dash, x1), y1)], fill=color, width=width)
    for y in range(y0, y1, dash + gap):
        draw.line([(x0, y), (x0, min(y + dash, y1))], fill=color, width=width)
        draw.line([(x1, y), (x1, min(y + dash, y1))], fill=color, width=width)
    return out


def _row_title(width: int, split: str, case: str, role: str) -> Image.Image:
    canvas = Image.new("RGB", (width, 36), "white")
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("arial.ttf", 16)
        small = ImageFont.truetype("arial.ttf", 12)
    except OSError:
        font = ImageFont.load_default()
        small = ImageFont.load_default()
    draw.text((6, 2), f"{split}/{case}", fill=(20, 20, 20), font=font)
    draw.text((150, 5), role, fill=(85, 85, 85), font=small)
    draw.line([(0, 34), (width, 34)], fill=(210, 216, 224), width=1)
    return canvas


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    panel_rows = []

    for split, case, role in CASES:
        cdir = _case_dir(split, case)
        frames, _ = read_mha(_first_match(cdir / "images", "*frames.mha"))
        frames = _as_hwt(frames)
        n_frames = frames.shape[2]
        gt, _ = read_mha(_first_match(cdir / "targets", "*labels.mha"))
        raw, _ = read_mha(TRACKRAD1ST_ROOT / split / case / "prediction.mha")
        hybrid, _ = read_mha(HYBRID_ROOT / split / case / "prediction.mha")
        gt = _as_hwt(gt, n_frames)
        raw = _as_hwt(raw, n_frames)
        hybrid = _as_hwt(hybrid, n_frames)

        center = CENTER_FRAMES[case]
        frame_indices = [min(max(center + offset, 0), n_frames - 1) for offset in WINDOW_OFFSETS]
        labelled = []
        row_stats = {"split": split, "case": case, "role": role, "center_frame": center}
        for idx, frame_idx in enumerate(frame_indices):
            rel = ["t-2", "t", "t+2"][idx]
            base = _normalize_frame(frames[:, :, frame_idx])
            gt_i = gt[:, :, frame_idx] > 0
            raw_tile = _overlay(base, [(gt_i, COLORS["gt"]), (raw[:, :, frame_idx], COLORS["raw"])])
            gated_tile = _overlay(base, [(gt_i, COLORS["gt"]), (hybrid[:, :, frame_idx], COLORS["hybrid"])])
            raw_d = _dice(raw[:, :, frame_idx], gt_i)
            gated_d = _dice(hybrid[:, :, frame_idx], gt_i)
            row_stats[f"frame_{rel}"] = frame_idx
            row_stats[f"raw_dice_{rel}"] = f"{raw_d:.6f}"
            row_stats[f"hybrid_dice_{rel}"] = f"{gated_d:.6f}"
            raw_resized = _resize(raw_tile)
            gated_resized = _resize(gated_tile)
            if idx == 1:
                if case in {"A_013", "A_018"}:
                    raw_resized = _draw_scaled_dashed_box(raw_resized, raw[:, :, frame_idx])
                elif case == "C_017":
                    gated_resized = _draw_scaled_dashed_box(gated_resized, hybrid[:, :, frame_idx])
            labelled.append(_draw_label(raw_resized, f"Raw {rel}", f"f{frame_idx:03d} D={raw_d:.2f}"))
            labelled.append(_draw_label(gated_resized, f"Gated {rel}", f"f{frame_idx:03d} D={gated_d:.2f}"))

        gap = 6
        content_w = sum(t.width for t in labelled) + gap * (len(labelled) - 1)
        content_h = max(t.height for t in labelled)
        title = _row_title(content_w, split, case, role)
        row_img = Image.new("RGB", (content_w, title.height + content_h), "white")
        row_img.paste(title, (0, 0))
        x = 0
        for tile in labelled:
            row_img.paste(tile, (x, title.height))
            x += tile.width + gap
        panel_rows.append(row_img)
        rows.append(row_stats)

    gap = 16
    figure_w = max(r.width for r in panel_rows)
    figure_h = sum(r.height for r in panel_rows) + gap * (len(panel_rows) - 1)
    figure = Image.new("RGB", (figure_w, figure_h), "white")
    y = 0
    for row_img in panel_rows:
        figure.paste(row_img, (0, y))
        y += row_img.height + gap
    fig_path = OUT_DIR / "figure2_trackrad_overlay_panel.png"
    figure.save(fig_path, dpi=(300, 300))

    with open(OUT_DIR / "figure2_overlay_selection.csv", "w", newline="", encoding="utf-8") as f:
        fieldnames = list(rows[0].keys())
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(fig_path)
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()
