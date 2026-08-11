from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = PROJECT_ROOT / "reports" / "ismrm_2027_reliability_gated_tracking" / "figures"


W, H = 1800, 1050
COLORS = {
    "bg": "#ffffff",
    "text": "#1f2933",
    "muted": "#5f6b7a",
    "line": "#6b7280",
    "input": "#e8f2ff",
    "tracker": "#eaf8ef",
    "monitor": "#fff2d8",
    "green": "#dff5e7",
    "yellow": "#fff4cc",
    "red": "#ffe5e5",
    "output": "#edf0ff",
    "memory": "#e9f7f7",
    "border": "#3d4a5c",
}


BOXES = {
    "frames": (90, 160, 360, 285, "MR-linac\nimage sequence"),
    "first": (90, 360, 360, 485, "First-frame\ntarget mask"),
    "tracker": (500, 225, 820, 420, "Fine-tuned\nSAM2 / MedSAM2\ntracker"),
    "raw": (940, 255, 1195, 390, "Raw tracker\nmask"),
    "monitor": (1320, 220, 1665, 425, "Causal reliability\nmonitor"),
    "green": (1320, 545, 1545, 660, "Green\noutput + write memory"),
    "yellow": (1040, 545, 1265, 660, "Yellow\noutput + selective memory"),
    "red": (760, 545, 985, 660, "Red\noutput raw by default"),
    "cat": (760, 765, 985, 895, "Catastrophic\nfailure?"),
    "freeze": (1040, 765, 1265, 895, "No\nfreeze / avoid\nstable-history update"),
    "correct": (1320, 765, 1545, 895, "Yes\ncorrection /\nabsence handling"),
    "output": (1545, 605, 1725, 790, "Final online\ntarget mask"),
}


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "arialbd.ttf" if bold else "arial.ttf",
        "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
    ]
    for candidate in candidates:
        try:
            return ImageFont.truetype(candidate, size)
        except OSError:
            pass
    return ImageFont.load_default()


def _center_text(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int], text: str, size: int = 34) -> None:
    font = _font(size, bold=True)
    small = _font(max(24, size - 5), bold=False)
    lines = text.splitlines()
    line_heights = []
    widths = []
    fonts = []
    for i, line in enumerate(lines):
        f = font if i == 0 else small
        bbox = draw.textbbox((0, 0), line, font=f)
        widths.append(bbox[2] - bbox[0])
        line_heights.append(bbox[3] - bbox[1] + 9)
        fonts.append(f)
    total_h = sum(line_heights)
    x0, y0, x1, y1 = box
    y = y0 + ((y1 - y0) - total_h) / 2
    for line, w, h, f in zip(lines, widths, line_heights, fonts):
        x = x0 + ((x1 - x0) - w) / 2
        draw.text((x, y), line, fill=COLORS["text"], font=f)
        y += h


def _box(draw: ImageDraw.ImageDraw, key: str, fill: str) -> None:
    x0, y0, x1, y1, text = BOXES[key]
    draw.rounded_rectangle((x0, y0, x1, y1), radius=18, fill=fill, outline=COLORS["border"], width=3)
    _center_text(draw, (x0, y0, x1, y1), text, 31 if key not in {"tracker", "monitor"} else 30)


def _arrow(draw: ImageDraw.ImageDraw, start: tuple[int, int], end: tuple[int, int], label: str = "") -> None:
    draw.line((start, end), fill=COLORS["line"], width=5)
    ex, ey = end
    sx, sy = start
    dx = ex - sx
    dy = ey - sy
    if abs(dx) >= abs(dy):
        sign = 1 if dx > 0 else -1
        pts = [(ex, ey), (ex - sign * 20, ey - 12), (ex - sign * 20, ey + 12)]
    else:
        sign = 1 if dy > 0 else -1
        pts = [(ex, ey), (ex - 12, ey - sign * 20), (ex + 12, ey - sign * 20)]
    draw.polygon(pts, fill=COLORS["line"])
    if label:
        font = _font(23)
        bbox = draw.textbbox((0, 0), label, font=font)
        lx = (sx + ex) / 2 - (bbox[2] - bbox[0]) / 2
        ly = (sy + ey) / 2 - 34
        draw.rounded_rectangle((lx - 8, ly - 5, lx + (bbox[2] - bbox[0]) + 8, ly + 28), radius=8, fill=COLORS["bg"])
        draw.text((lx, ly), label, fill=COLORS["muted"], font=font)


def _write_svg(path: Path) -> None:
    def rect(key: str, fill: str) -> str:
        x0, y0, x1, y1, text = BOXES[key]
        lines = text.splitlines()
        line_height = 34
        start_y = y0 + (y1 - y0 - line_height * len(lines)) / 2 + 26
        tspans = "\n".join(
            f'<tspan x="{(x0 + x1) / 2}" y="{start_y + i * line_height:.0f}">{line}</tspan>'
            for i, line in enumerate(lines)
        )
        return (
            f'<rect x="{x0}" y="{y0}" width="{x1-x0}" height="{y1-y0}" rx="18" '
            f'fill="{fill}" stroke="{COLORS["border"]}" stroke-width="3"/>\n'
            f'<text text-anchor="middle" font-family="Arial, sans-serif" font-size="30" '
            f'font-weight="600" fill="{COLORS["text"]}">{tspans}</text>'
        )

    def arrow(x1: int, y1: int, x2: int, y2: int, label: str = "") -> str:
        label_svg = ""
        if label:
            label_svg = (
                f'<text x="{(x1+x2)/2}" y="{(y1+y2)/2 - 18}" text-anchor="middle" '
                f'font-family="Arial, sans-serif" font-size="23" fill="{COLORS["muted"]}">{label}</text>'
            )
        return (
            f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{COLORS["line"]}" '
            f'stroke-width="5" marker-end="url(#arrow)"/>{label_svg}'
        )

    content = f'''<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">
<defs>
  <marker id="arrow" markerWidth="10" markerHeight="10" refX="8" refY="3" orient="auto" markerUnits="strokeWidth">
    <path d="M0,0 L0,6 L9,3 z" fill="{COLORS["line"]}"/>
  </marker>
</defs>
<rect width="{W}" height="{H}" fill="{COLORS["bg"]}"/>
<text x="90" y="80" font-family="Arial, sans-serif" font-size="42" font-weight="600" fill="{COLORS["text"]}">Reliability-gated online MR-linac target tracking</text>
<text x="90" y="120" font-family="Arial, sans-serif" font-size="25" fill="{COLORS["muted"]}">Causal monitor controls memory admission and limits correction to high-confidence failures</text>
{rect("frames", COLORS["input"])}
{rect("first", COLORS["input"])}
{rect("tracker", COLORS["tracker"])}
{rect("raw", COLORS["tracker"])}
{rect("monitor", COLORS["monitor"])}
{rect("green", COLORS["green"])}
{rect("yellow", COLORS["yellow"])}
{rect("red", COLORS["red"])}
{rect("cat", COLORS["red"])}
{rect("freeze", COLORS["memory"])}
{rect("correct", COLORS["red"])}
{rect("output", COLORS["output"])}
{arrow(360, 223, 500, 295)}
{arrow(360, 423, 500, 350)}
{arrow(820, 322, 940, 322)}
{arrow(1195, 322, 1320, 322)}
{arrow(1490, 425, 1435, 545, "reliable")}
{arrow(1320, 425, 1155, 545, "uncertain")}
{arrow(1320, 425, 875, 545, "high risk")}
{arrow(875, 660, 875, 765)}
{arrow(985, 830, 1040, 830, "no")}
{arrow(985, 830, 1320, 830, "yes")}
{arrow(1545, 603, 1600, 640)}
{arrow(1265, 602, 1545, 680)}
{arrow(1265, 830, 1545, 735)}
{arrow(1545, 830, 1600, 790)}
</svg>'''
    path.write_text(content, encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (W, H), COLORS["bg"])
    draw = ImageDraw.Draw(img)
    draw.text((90, 50), "Reliability-gated online MR-linac target tracking", fill=COLORS["text"], font=_font(42, True))
    draw.text(
        (90, 98),
        "Causal monitor controls memory admission and limits correction to high-confidence failures",
        fill=COLORS["muted"],
        font=_font(25),
    )

    _box(draw, "frames", COLORS["input"])
    _box(draw, "first", COLORS["input"])
    _box(draw, "tracker", COLORS["tracker"])
    _box(draw, "raw", COLORS["tracker"])
    _box(draw, "monitor", COLORS["monitor"])
    _box(draw, "green", COLORS["green"])
    _box(draw, "yellow", COLORS["yellow"])
    _box(draw, "red", COLORS["red"])
    _box(draw, "cat", COLORS["red"])
    _box(draw, "freeze", COLORS["memory"])
    _box(draw, "correct", COLORS["red"])
    _box(draw, "output", COLORS["output"])

    _arrow(draw, (360, 223), (500, 295))
    _arrow(draw, (360, 423), (500, 350))
    _arrow(draw, (820, 322), (940, 322))
    _arrow(draw, (1195, 322), (1320, 322))
    _arrow(draw, (1490, 425), (1435, 545), "reliable")
    _arrow(draw, (1320, 425), (1155, 545), "uncertain")
    _arrow(draw, (1320, 425), (875, 545), "high risk")
    _arrow(draw, (875, 660), (875, 765))
    _arrow(draw, (985, 830), (1040, 830), "no")
    _arrow(draw, (985, 830), (1320, 830), "yes")
    _arrow(draw, (1545, 603), (1600, 640))
    _arrow(draw, (1265, 602), (1545, 680))
    _arrow(draw, (1265, 830), (1545, 735))
    _arrow(draw, (1545, 830), (1600, 790))

    png_path = OUT_DIR / "figure1_reliability_gated_pipeline.png"
    svg_path = OUT_DIR / "figure1_reliability_gated_pipeline.svg"
    img.save(png_path, dpi=(300, 300))
    _write_svg(svg_path)
    print(png_path)
    print(svg_path)


if __name__ == "__main__":
    main()
