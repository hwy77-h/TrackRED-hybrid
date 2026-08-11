from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


ROOT = Path(__file__).resolve().parents[2]
PKG = ROOT / "reports" / "ismrm_2027_reliability_gated_tracking"
FIG_DIR = PKG / "figures"
OUT = PKG / "ismrm_2027_reliability_gated_tracking_review.docx"

BLUE = RGBColor(46, 116, 181)
DARK_BLUE = RGBColor(31, 77, 120)
INK = RGBColor(31, 41, 51)
MUTED = RGBColor(95, 107, 122)
LIGHT_FILL = "F2F4F7"
CALLOUT_FILL = "F4F6F9"


def _set_cell_shading(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tc_pr.append(shd)
    shd.set(qn("w:fill"), fill)


def _set_cell_width(cell, width_dxa: int) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_w = tc_pr.find(qn("w:tcW"))
    if tc_w is None:
        tc_w = OxmlElement("w:tcW")
        tc_pr.append(tc_w)
    tc_w.set(qn("w:w"), str(width_dxa))
    tc_w.set(qn("w:type"), "dxa")


def _set_cell_margins(table, top=80, start=120, bottom=80, end=120) -> None:
    tbl_pr = table._tbl.tblPr
    margins = tbl_pr.find(qn("w:tblCellMar"))
    if margins is None:
        margins = OxmlElement("w:tblCellMar")
        tbl_pr.append(margins)
    for tag, value in (("top", top), ("start", start), ("bottom", bottom), ("end", end)):
        node = margins.find(qn(f"w:{tag}"))
        if node is None:
            node = OxmlElement(f"w:{tag}")
            margins.append(node)
        node.set(qn("w:w"), str(value))
        node.set(qn("w:type"), "dxa")


def _set_table_width(table, width_dxa: int = 9360, indent_dxa: int = 120) -> None:
    tbl_pr = table._tbl.tblPr
    tbl_w = tbl_pr.find(qn("w:tblW"))
    if tbl_w is None:
        tbl_w = OxmlElement("w:tblW")
        tbl_pr.append(tbl_w)
    tbl_w.set(qn("w:w"), str(width_dxa))
    tbl_w.set(qn("w:type"), "dxa")
    tbl_ind = tbl_pr.find(qn("w:tblInd"))
    if tbl_ind is None:
        tbl_ind = OxmlElement("w:tblInd")
        tbl_pr.append(tbl_ind)
    tbl_ind.set(qn("w:w"), str(indent_dxa))
    tbl_ind.set(qn("w:type"), "dxa")
    table.autofit = False
    table.alignment = WD_TABLE_ALIGNMENT.LEFT


def _set_run(run, size=None, bold=None, color=None, italic=None):
    run.font.name = "Calibri"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic
    if color is not None:
        run.font.color.rgb = color


def _style_doc(doc: Document) -> None:
    section = doc.sections[0]
    section.page_width = Inches(8.5)
    section.page_height = Inches(11)
    section.top_margin = Inches(1)
    section.bottom_margin = Inches(1)
    section.left_margin = Inches(1)
    section.right_margin = Inches(1)
    section.header_distance = Inches(0.492)
    section.footer_distance = Inches(0.492)

    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
    normal.font.size = Pt(11)
    normal.font.color.rgb = INK
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.10

    for name, size, color, before, after in [
        ("Heading 1", 16, BLUE, 16, 8),
        ("Heading 2", 13, BLUE, 12, 6),
        ("Heading 3", 12, DARK_BLUE, 8, 4),
    ]:
        style = doc.styles[name]
        style.font.name = "Calibri"
        style._element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
        style.font.size = Pt(size)
        style.font.color.rgb = color
        style.font.bold = True
        style.paragraph_format.space_before = Pt(before)
        style.paragraph_format.space_after = Pt(after)


def _paragraph(doc: Document, text: str = "", style: str | None = None, bold_prefix: str | None = None):
    p = doc.add_paragraph(style=style)
    if bold_prefix and text.startswith(bold_prefix):
        r = p.add_run(bold_prefix)
        _set_run(r, bold=True)
        r = p.add_run(text[len(bold_prefix):])
        _set_run(r)
    else:
        r = p.add_run(text)
        _set_run(r)
    return p


def _heading(doc: Document, text: str, level: int = 1):
    return doc.add_heading(text, level=level)


def _callout(doc: Document, label: str, text: str) -> None:
    table = doc.add_table(rows=1, cols=1)
    _set_table_width(table)
    _set_cell_margins(table)
    cell = table.cell(0, 0)
    _set_cell_shading(cell, CALLOUT_FILL)
    p = cell.paragraphs[0]
    p.paragraph_format.space_after = Pt(0)
    r = p.add_run(label + " ")
    _set_run(r, bold=True, color=DARK_BLUE)
    r = p.add_run(text)
    _set_run(r)


def _metrics_table(doc: Document) -> None:
    _heading(doc, "Table 1. Local TrackRAD labeled evaluation", 2)
    headers = ["Method", "N", "Dice", "CD (mm)", "HD95 (mm)", "MASD (mm)", "Low-Dice", "Raw", "Corr."]
    rows = [
        ["Raw fine-tuned tracker", "88", "0.8997", "6.5653", "8.1407", "6.2123", "6", "-", "-"],
        ["ZeroTune current", "88", "0.8842", "5.3733", "7.4613", "4.9534", "8", "-", "-"],
        ["Reliability-gated hybrid", "88", "0.9035", "5.1758", "6.7514", "4.8045", "3", "0.9486", "0.0383"],
    ]
    widths = [2380, 500, 760, 980, 980, 980, 1160, 810, 810]
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    _set_table_width(table)
    _set_cell_margins(table)
    for i, h in enumerate(headers):
        cell = table.rows[0].cells[i]
        _set_cell_width(cell, widths[i])
        _set_cell_shading(cell, LIGHT_FILL)
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER if i else WD_ALIGN_PARAGRAPH.LEFT
        r = p.add_run(h)
        _set_run(r, size=7.6, bold=True, color=INK)
    for row in rows:
        cells = table.add_row().cells
        for i, value in enumerate(row):
            _set_cell_width(cells[i], widths[i])
            cells[i].vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p = cells[i].paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if i == 0 else WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_after = Pt(0)
            r = p.add_run(value)
            _set_run(r, size=7.6)
    p = doc.add_paragraph()
    r = p.add_run("Note. CD denotes center distance. In-plane MHA spacing was 1.0 x 1.0 mm for 87/88 TrackRAD cases and 0.998901 x 0.998901 mm for one case; distance metrics are therefore reported in mm after in-plane spacing interpretation. Runtime will be added after same-hardware remeasurement.")
    _set_run(r, size=9, color=MUTED)


def _add_figure(doc: Document, title: str, img_path: Path, caption: str, width_inches: float) -> None:
    _heading(doc, title, 2)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    run.add_picture(str(img_path), width=Inches(width_inches))
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.LEFT
    r = cap.add_run(caption)
    _set_run(r, size=9, color=MUTED)


def _references(doc: Document) -> None:
    _heading(doc, "References", 1)
    refs = [
        "Kirillov A, Mintun E, Ravi N, et al. Segment Anything. arXiv:2304.02643, 2023.",
        "Ravi N, Gabeur V, Hu YT, et al. SAM 2: Segment Anything in Images and Videos. arXiv:2408.00714, 2024.",
        "Ma J, He Y, Li F, Han L, You C, Wang B. Segment anything in medical images. Nature Communications. 2024;15:654.",
        "Wang Y, Fan Y, Zhao Y, et al. TrackRAD2025 challenge dataset: real-time tumor tracking for MRI-guided radiotherapy. Medical Physics. 2025.",
        "Blocker TJ, Gorts PAW, Wang Y, et al. MRIgRT real-time target tracking: TrackRAD2025 challenge report. Medical Image Analysis. 2026;112:104134.",
    ]
    for i, ref in enumerate(refs, 1):
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Inches(0.25)
        p.paragraph_format.first_line_indent = Inches(-0.25)
        p.paragraph_format.space_after = Pt(3)
        r = p.add_run(f"{i}. {ref}")
        _set_run(r, size=9)


def build() -> None:
    doc = Document()
    _style_doc(doc)

    title = doc.add_paragraph()
    title.paragraph_format.space_after = Pt(3)
    r = title.add_run("Reliability-Gated Online Target Tracking for MRI-Guided Radiotherapy")
    _set_run(r, size=21, bold=True, color=DARK_BLUE)
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(10)
    r = p.add_run("ISMRM 2027 standard abstract review draft | Authors and affiliations TBD")
    _set_run(r, size=10, color=MUTED)

    _callout(
        doc,
        "Contribution.",
        "A causal reliability layer around a fine-tuned SAM2/MedSAM2-style tracker, using reliability monitoring, memory admission, and catastrophic-only correction for online MR-linac target tracking.",
    )

    _heading(doc, "Synopsis", 1)
    _paragraph(
        doc,
        "Online target tracking is important for MRI-guided radiotherapy, but strong segmentation trackers may still produce drift, mask collapse, or hallucination. We propose a conservative reliability-gated tracking framework built around a fine-tuned SAM2/MedSAM2-style tracker. The framework uses causal temporal and shape cues to monitor mask reliability, regulate memory updates, and restrict correction to high-confidence catastrophic failures. In a local TrackRAD labeled evaluation, the reliability-gated hybrid preserved the raw tracker output for most frames while reducing low-Dice cases and improving center and surface distance metrics. These results support reliability-aware tracking as an interpretable online safety layer for MR-guided treatment workflows.",
    )

    _heading(doc, "Introduction", 1)
    _paragraph(
        doc,
        "MRI-guided radiotherapy and MR-linac systems enable repeated imaging during treatment, creating an opportunity for online target tracking and motion-aware guidance [4,5]. Foundation-model-based segmentation trackers can propagate a first-frame target annotation through MR image sequences with strong average accuracy [1-3]. However, online treatment workflows also require reliability: an algorithm should detect unstable masks, avoid propagating corrupted memory, and handle rare failures such as target hallucination or mask collapse.",
    )
    _paragraph(
        doc,
        "We propose a conservative reliability-gated framework for online MR-linac target segmentation. Rather than replacing the fine-tuned tracker backbone, the method adds a causal reliability layer that controls memory admission and limits output correction to high-confidence failures.",
    )

    _heading(doc, "Materials and Methods", 1)
    _paragraph(
        doc,
        "The framework receives a 2D MR-linac image sequence and a binary target mask on the first frame. A fine-tuned SAM2/MedSAM2-style tracker generates the primary mask sequence, while ZeroTune is used only as a same-frame backup candidate for fallback and absence handling. For each subsequent frame, the reliability monitor evaluates current and historical mask consistency using only causal information, including area consistency, previous-frame overlap, center displacement, component structure, seed-area consistency, and consecutive warning state. Thresholds were set on labeled development and failure-analysis cases using non-parametric quantiles plus conservative safety margins, then held fixed for causal test-time inference.",
    )
    _paragraph(
        doc,
        "Frames are assigned to reliability states (Figure 1). Reliable frames are emitted and written to stable history. Uncertain frames are emitted with selective memory admission. High-risk frames are not automatically replaced; correction or absence handling is triggered only when multiple cues indicate catastrophic failure. This non-invasive default is designed to reduce false-positive fallback intervention while maintaining online operation.",
    )
    _paragraph(
        doc,
        "Performance was evaluated on the labeled TrackRAD dataset [4,5] using Dice similarity coefficient, center distance, Hausdorff distance 95% (HD95), mean average surface distance (MASD), low-Dice case count, and intervention ratios. CAMUS analyses are retained only as internal supporting material for memory-admission behavior and are not included as a primary abstract claim.",
    )

    _heading(doc, "Results", 1)
    _paragraph(
        doc,
        "On the local TrackRAD 88-case evaluation, the reliability-gated hybrid improved mean Dice from 0.8997 to 0.9035 compared with the raw fine-tuned tracker and reduced Dice < 0.80 cases from 6 to 3 (Table 1). Center distance improved from 6.5653 to 5.1758 mm, HD95 from 8.1407 to 6.7514 mm, and MASD from 6.2123 to 4.8045 mm. The accepted raw-tracker ratio was 0.9486, while correction/fallback was limited to 0.0383 of frames, supporting the conservative intervention design. Existing local timing logs indicate 0.0327 s/frame for the reliability-gated hybrid; final throughput will be remeasured under identical hardware before submission.",
    )
    _paragraph(
        doc,
        "Qualitative examples (Figure 2) illustrate two roles of the reliability gate: suppressing target hallucination during thorax absence and exposing a boundary case where aggressive fallback can degrade an otherwise accurate raw tracker. These examples motivate conservative correction: reliability states should inform observability and memory admission, but disagreement alone should not force output replacement.",
    )
    _metrics_table(doc)

    doc.add_page_break()
    _add_figure(
        doc,
        "Figure 1. Reliability-gated tracking pipeline",
        FIG_DIR / "figure1_reliability_gated_pipeline.png",
        "A fine-tuned SAM2/MedSAM2-style tracker generates the primary mask. A causal reliability monitor routes reliable frames to memory update, treats uncertain frames with selective memory admission, and restricts correction or absence handling to high-confidence catastrophic failures.",
        6.3,
    )
    _add_figure(
        doc,
        "Figure 2. Representative TrackRAD cases",
        FIG_DIR / "figure2_trackrad_overlay_panel.png",
        "Temporal windows compare raw tracker and reliability-gated outputs at t-2, t, and t+2 around selected failure frames, showing how hallucination, absence handling, or degradation evolves online.",
        5.8,
    )

    _heading(doc, "Discussion", 1)
    _paragraph(
        doc,
        "The results suggest that reliability gating can provide an interpretable safety layer around strong foundation-model trackers. The key design choice is conservative intervention: most abnormal frames should be observed or handled through memory admission rather than immediately replaced. This is relevant for MR-guided radiotherapy, where false-positive correction may be harmful and online methods cannot use future frames.",
    )
    _paragraph(
        doc,
        "The current method is rule-based and should be interpreted as a reliability framework rather than a fully learned failure detector. Future work should calibrate reliability scores across anatomy and scanners, improve recovery candidate quality, and evaluate latency and robustness in treatment-like workflows.",
    )

    _heading(doc, "Conclusion", 1)
    _paragraph(
        doc,
        "A conservative reliability gate can augment SAM2/MedSAM2-style MR-linac target tracking by regulating memory updates and limiting correction to high-confidence failures. This provides an interpretable causal safety layer for online MRI-guided radiotherapy tracking.",
    )

    _heading(doc, "Advisor Feedback Decisions", 1)
    questions = [
        "Keep MRI-Guided Radiotherapy in the title and mention MR-linac systems explicitly in the Synopsis/Introduction.",
        "Move CAMUS out of the main abstract claim; keep it as internal supporting material only if space allows.",
        "Add runtime/fps after same-hardware remeasurement; current local timing is noted only as preliminary.",
        "TrackRAD references [4] and [5] are retained as the primary dataset/challenge citations.",
    ]
    for q in questions:
        p = doc.add_paragraph(style=None)
        p.style = doc.styles["Normal"]
        p.paragraph_format.left_indent = Inches(0.25)
        p.paragraph_format.first_line_indent = Inches(-0.25)
        r = p.add_run("- " + q)
        _set_run(r)

    _references(doc)
    doc.save(OUT)
    print(OUT)


if __name__ == "__main__":
    build()
