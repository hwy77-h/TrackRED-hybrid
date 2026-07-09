from __future__ import annotations

import json
from pathlib import Path

from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


PROJECT_ROOT = Path(__file__).resolve().parent
REPORT_DIR = PROJECT_ROOT / "reports"
OUTPUT_DOCX = REPORT_DIR / "TrackRAD-ZeroTune阶段性完整报告_含离线研究线.docx"
ONLINE_JSON = REPORT_DIR / "method_comparison.json"
BACKWARD_JSON = PROJECT_ROOT / "outputs_offline_backward" / "backward_summary.json"
PSEUDO_JSON = REPORT_DIR / "pseudo_label_summary.json"
TAIL_IMAGE = PROJECT_ROOT / "outputs_visualizations" / "A_001_tail_90_99_sweep_best.png"
RED_IMAGE = PROJECT_ROOT / "outputs_visualizations" / "A_001_area_collapse_red_frames.png"


def _fmt(value, digits=4) -> str:
    if value == "":
        return "-"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _shade(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def _cell(cell, text: str, bold: bool = False) -> None:
    cell.text = ""
    p = cell.paragraphs[0]
    p.paragraph_format.space_after = Pt(0)
    r = p.add_run(text)
    r.bold = bold
    r.font.size = Pt(8.5)
    r.font.name = "Microsoft YaHei"
    r._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")


def _style(doc: Document) -> None:
    sec = doc.sections[0]
    sec.top_margin = Inches(1)
    sec.bottom_margin = Inches(1)
    sec.left_margin = Inches(1)
    sec.right_margin = Inches(1)
    sec.header_distance = Inches(0.492)
    sec.footer_distance = Inches(0.492)
    normal = doc.styles["Normal"]
    normal.font.name = "Microsoft YaHei"
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
    normal.font.size = Pt(10.5)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.10
    for name, size, color in [("Heading 1", 16, "2E74B5"), ("Heading 2", 13, "2E74B5"), ("Heading 3", 12, "1F4D78")]:
        s = doc.styles[name]
        s.font.name = "Microsoft YaHei"
        s._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
        s.font.size = Pt(size)
        s.font.color.rgb = RGBColor.from_string(color)
        s.paragraph_format.space_before = Pt(12)
        s.paragraph_format.space_after = Pt(6)


def _title(doc: Document) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_after = Pt(3)
    r = p.add_run("TrackRAD-ZeroTune 阶段性完整报告")
    r.bold = True
    r.font.name = "Microsoft YaHei"
    r._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
    r.font.size = Pt(20)
    r.font.color.rgb = RGBColor.from_string("0B2545")
    meta = doc.add_paragraph("范围：在线主链路 + 离线研究线 | 数据：5 个 labeled training cases")
    meta.runs[0].font.color.rgb = RGBColor.from_string("555555")


def _bullets(doc: Document, items: list[str]) -> None:
    for item in items:
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Inches(0.25)
        p.paragraph_format.first_line_indent = Inches(-0.15)
        p.add_run("- ").bold = True
        p.add_run(item)


def _table(doc: Document, headers: list[str], rows: list[list[str]], widths: list[float] | None = None) -> None:
    table = doc.add_table(rows=1, cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = "Table Grid"
    for i, header in enumerate(headers):
        c = table.rows[0].cells[i]
        _shade(c, "F2F4F7")
        _cell(c, header, bold=True)
        if widths:
            c.width = Inches(widths[i])
    for row in rows:
        cells = table.add_row().cells
        for i, value in enumerate(row):
            _cell(cells[i], value)
            cells[i].vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            if widths:
                cells[i].width = Inches(widths[i])


def _online_section(doc: Document, online: dict) -> None:
    doc.add_heading("Online Causal Pipeline", level=1)
    doc.add_paragraph(
        "在线主链路严格 causal：只使用首帧标注、当前帧和历史帧，不使用未来帧。当前最佳版本为 "
        "Collapse Fallback，即 SAM2 causal + trusted-stable memory admission + area-collapse Red detection + TV-L1 fallback。"
    )
    rows = []
    for row in online["summary"]:
        rows.append(
            [
                row["method"],
                _fmt(row["mean_dice"]),
                _fmt(row["mean_center_distance_px"]),
                _fmt(row["mean_hd95_px"]),
                _fmt(row["mean_masd_px"]),
                _fmt(row["total_red_frames"]),
            ]
        )
    _table(doc, ["Method", "Mean Dice", "Center Dist", "HD95", "MASD", "Red Frames"], rows, [1.45, 0.85, 0.95, 0.85, 0.85, 0.85])
    best = online["best_config"]
    doc.add_paragraph(f"推荐 gate 配置：collapse_area_min={best['collapse_area_min']}，collapse_iou_max={best['collapse_iou_max']}。")


def _offline_section(doc: Document, backward: list[dict], pseudo: dict) -> None:
    doc.add_heading("Offline Research Line", level=1)
    doc.add_paragraph(
        "离线研究线不进入 Grand Challenge 实时主链路。它使用完整序列进行 backward SAM2、forward/backward agreement "
        "和 pseudo-label 筛选，目标是分析上限、定位失败段、为 unlabeled cases 生成高置信伪标签。"
    )
    rows = [
        [
            item["case"],
            _fmt(item["mean_dice"]),
            _fmt(item["mean_center_distance_px"]),
            _fmt(item["runtime_per_frame_seconds"], 3),
            _fmt(item.get("pseudo_high_confidence_ratio", "")),
            _fmt(item.get("pseudo_mean_forward_backward_iou", "")),
        ]
        for item in backward
    ]
    _table(doc, ["Case", "Backward Dice", "Backward CD", "Runtime/frame", "Pseudo Hi Ratio", "F/B IoU"], rows, [0.7, 0.9, 0.9, 0.9, 1.05, 0.85])
    agg = pseudo["aggregate"]
    doc.add_paragraph(
        f"整体伪标签结果：{agg['total_high_confidence_frames']} / {agg['total_frames']} 帧为高置信，"
        f"平均 high-confidence ratio={agg['mean_high_confidence_ratio']:.3f}，"
        f"平均 forward/backward IoU={agg['mean_forward_backward_iou']:.3f}，"
        f"高置信帧平均 Dice={agg['mean_high_confidence_dice']:.4f}。"
    )
    pseudo_rows = [
        [
            row["case"],
            f"{row['high_confidence_frames']} / {row['n_frames']}",
            _fmt(row["high_confidence_ratio"]),
            _fmt(row["mean_forward_backward_iou"]),
            _fmt(row["high_confidence_dice"]),
        ]
        for row in pseudo["by_case"]
    ]
    _table(doc, ["Case", "High-Conf Frames", "High-Conf Ratio", "F/B IoU", "High-Conf Dice"], pseudo_rows, [0.7, 1.25, 1.05, 0.9, 1.05])


def _visual_section(doc: Document) -> None:
    doc.add_heading("Failure Case Evidence", level=1)
    doc.add_paragraph(
        "A_001 是当前最关键的 failure case。在线主链路在尾帧检测到 area-collapse Red 后触发 fallback；"
        "离线研究线进一步显示 A_001 forward/backward agreement 只有 61%，说明该 case 的不稳定段确实更难。"
    )
    if TAIL_IMAGE.exists():
        doc.add_picture(str(TAIL_IMAGE), width=Inches(6.2))
    if RED_IMAGE.exists():
        doc.add_paragraph("Red frames only: fallback 后黄色轮廓更接近 GT。")
        doc.add_picture(str(RED_IMAGE), width=Inches(6.2))


def main() -> None:
    online = json.loads(ONLINE_JSON.read_text(encoding="utf-8"))
    backward = json.loads(BACKWARD_JSON.read_text(encoding="utf-8"))
    pseudo = json.loads(PSEUDO_JSON.read_text(encoding="utf-8"))
    doc = Document()
    _style(doc)
    _title(doc)
    doc.add_heading("Executive Summary", level=1)
    _bullets(
        doc,
        [
            "在线主链路已经形成可运行版本：Collapse Fallback 五例平均 Dice=0.9524，平均 Center Distance=1.5113 px。",
            "A_001 的 area-collapse fallback 带来可测提升：Dice 从 0.9041 提升到 0.9122。",
            "离线 backward SAM2 和 forward/backward agreement 已完成；5 个 case 共筛出 774 / 815 帧高置信伪标签。",
            "离线线不用于实时提交，但为 failure analysis、pseudo-label factory 和 477 unlabeled cases 扩展提供基础。",
        ],
    )
    _online_section(doc, online)
    _offline_section(doc, backward, pseudo)
    _visual_section(doc)
    doc.add_heading("Next Step", level=1)
    _bullets(
        doc,
        [
            "将当前 online Collapse Fallback 固定为默认主链路 baseline。",
            "准备 unlabeled cases 批处理：forward online、backward offline、agreement filtering、pseudo-label summary。",
            "CoTracker 暂时作为第三方离线仲裁分支，优先在 A_001 这类低一致 case 上验证价值。",
        ],
    )
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    doc.save(OUTPUT_DOCX)
    print(f"Saved full report to: {OUTPUT_DOCX}")


if __name__ == "__main__":
    main()
