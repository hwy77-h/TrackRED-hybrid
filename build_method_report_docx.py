from __future__ import annotations

import json
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


PROJECT_ROOT = Path(__file__).resolve().parent
REPORT_DIR = PROJECT_ROOT / "reports"
OUTPUT_DOCX = REPORT_DIR / "TrackRAD-ZeroTune方法对比简报.docx"
DATA_JSON = REPORT_DIR / "method_comparison.json"
TAIL_IMAGE = PROJECT_ROOT / "outputs_visualizations" / "A_001_tail_90_99_sweep_best.png"
RED_IMAGE = PROJECT_ROOT / "outputs_visualizations" / "A_001_area_collapse_red_frames.png"


def _set_cell_shading(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def _set_cell_text(cell, text: str, bold: bool = False) -> None:
    cell.text = ""
    paragraph = cell.paragraphs[0]
    paragraph.paragraph_format.space_after = Pt(0)
    run = paragraph.add_run(text)
    run.bold = bold
    run.font.size = Pt(9)


def _fmt(value, digits=4) -> str:
    if value == "":
        return "-"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _style_document(doc: Document) -> None:
    section = doc.sections[0]
    section.top_margin = Inches(1)
    section.bottom_margin = Inches(1)
    section.left_margin = Inches(1)
    section.right_margin = Inches(1)
    section.header_distance = Inches(0.492)
    section.footer_distance = Inches(0.492)

    normal = doc.styles["Normal"]
    normal.font.name = "Microsoft YaHei"
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
    normal.font.size = Pt(10.5)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.10

    for style_name, size, color in [
        ("Heading 1", 16, "2E74B5"),
        ("Heading 2", 13, "2E74B5"),
        ("Heading 3", 12, "1F4D78"),
    ]:
        style = doc.styles[style_name]
        style.font.name = "Microsoft YaHei"
        style._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
        style.font.size = Pt(size)
        style.font.color.rgb = RGBColor.from_string(color)
        style.paragraph_format.space_before = Pt(12)
        style.paragraph_format.space_after = Pt(6)


def _add_title(doc: Document) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_after = Pt(3)
    run = p.add_run("TrackRAD-ZeroTune 方法对比简报")
    run.bold = True
    run.font.name = "Microsoft YaHei"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
    run.font.size = Pt(20)
    run.font.color.rgb = RGBColor.from_string("0B2545")
    meta = doc.add_paragraph("对象：Raw SAM2 / Trusted Gate / Collapse Fallback | 数据：A_001, A_003, A_004, A_005, A_006")
    meta.runs[0].font.color.rgb = RGBColor.from_string("555555")


def _add_summary_table(doc: Document, rows: list[dict]) -> None:
    table = doc.add_table(rows=1, cols=7)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = "Table Grid"
    headers = ["Method", "Mean Dice", "Center Dist", "HD95", "MASD", "Red Frames", "Stable Updates"]
    widths = [1.45, 0.85, 0.95, 0.85, 0.85, 0.85, 1.0]
    for idx, header in enumerate(headers):
        cell = table.rows[0].cells[idx]
        _set_cell_shading(cell, "F2F4F7")
        _set_cell_text(cell, header, bold=True)
        cell.width = Inches(widths[idx])
    for row in rows:
        cells = table.add_row().cells
        values = [
            row["method"],
            _fmt(row["mean_dice"]),
            _fmt(row["mean_center_distance_px"]),
            _fmt(row["mean_hd95_px"]),
            _fmt(row["mean_masd_px"]),
            _fmt(row["total_red_frames"]),
            _fmt(row["total_stable_updates"]),
        ]
        for idx, value in enumerate(values):
            _set_cell_text(cells[idx], value)
            cells[idx].vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            cells[idx].width = Inches(widths[idx])


def _add_case_table(doc: Document, rows: list[dict]) -> None:
    cases = ["A_001", "A_003", "A_004", "A_005", "A_006"]
    table = doc.add_table(rows=1, cols=4)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = "Table Grid"
    headers = ["Case", "Raw SAM2", "Trusted Gate", "Collapse Fallback"]
    for idx, header in enumerate(headers):
        cell = table.rows[0].cells[idx]
        _set_cell_shading(cell, "F2F4F7")
        _set_cell_text(cell, header, bold=True)
    for case in cases:
        by_method = {row["method"]: row for row in rows if row["case"] == case}
        cells = table.add_row().cells
        values = [
            case,
            _fmt(by_method["Raw SAM2"]["mean_dice"]),
            _fmt(by_method["Trusted Gate"]["mean_dice"]),
            _fmt(by_method["Collapse Fallback"]["mean_dice"]),
        ]
        for idx, value in enumerate(values):
            _set_cell_text(cells[idx], value)


def _add_bullets(doc: Document, items: list[str]) -> None:
    for item in items:
        p = doc.add_paragraph(style=None)
        p.paragraph_format.left_indent = Inches(0.25)
        p.paragraph_format.first_line_indent = Inches(-0.15)
        run = p.add_run("- ")
        run.bold = True
        p.add_run(item)


def main() -> None:
    data = json.loads(DATA_JSON.read_text(encoding="utf-8"))
    doc = Document()
    _style_document(doc)
    _add_title(doc)

    doc.add_heading("Executive Summary", level=1)
    best = data["best_config"]
    doc.add_paragraph(
        "Collapse Fallback 是当前最优在线主链路版本。它在保持其它四个 case 不被误伤的前提下，"
        "通过 area-collapse Red 检测触发 TV-L1 fallback，改善了 A_001 尾帧 mask collapse。"
    )
    doc.add_paragraph(
        f"当前推荐配置：collapse_area_min={best['collapse_area_min']}，"
        f"collapse_iou_max={best['collapse_iou_max']}。"
    )

    doc.add_heading("Method Summary", level=1)
    _add_summary_table(doc, data["summary"])

    doc.add_heading("Per-Case Dice", level=1)
    _add_case_table(doc, data["by_case"])

    doc.add_heading("Key Observations", level=1)
    _add_bullets(
        doc,
        [
            "Raw SAM2 已经是很强的零微调基线，但 A_001 尾帧出现明显 mask collapse。",
            "Trusted Gate 的主要价值是让 stable history 持续更新，解决 Yellow 过多问题；它本身不改变 mask，所以指标几乎不变。",
            "Collapse Fallback 在 A_001 的 93、96、97、98、99 帧触发 Red，A_001 Dice 从 0.9041 提升到 0.9122。",
            "五例平均 Dice 从 0.9507 提升到 0.9524，平均 Center Distance 从 1.5697 px 降到 1.5113 px。",
        ],
    )

    doc.add_heading("Visual Evidence", level=1)
    if TAIL_IMAGE.exists():
        doc.add_paragraph("A_001 frames 90-99：红色为 GT，蓝色为 Raw SAM2，黄色为 ZeroTune。")
        doc.add_picture(str(TAIL_IMAGE), width=Inches(6.2))
    if RED_IMAGE.exists():
        doc.add_paragraph("A_001 area-collapse Red frames：fallback 后黄色轮廓更接近 GT。")
        doc.add_picture(str(RED_IMAGE), width=Inches(6.2))

    doc.add_heading("Next Step", level=1)
    doc.add_paragraph(
        "建议进入离线研究线：实现 backward SAM2 和 CoTracker agreement analysis，"
        "把当前在线主链路作为固定 baseline，进一步构建 pseudo-label factory。"
    )

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    doc.save(OUTPUT_DOCX)
    print(f"Saved DOCX report to: {OUTPUT_DOCX}")


if __name__ == "__main__":
    main()
