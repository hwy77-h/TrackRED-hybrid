from __future__ import annotations

import html
import re
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


ROOT = Path(__file__).resolve().parents[2]
PKG = ROOT / "reports" / "ismrm_2027_reliability_gated_tracking"
FIG_DIR = PKG / "figures"
MD_PATH = PKG / "abstract_ismrm_ready_draft.md"
OUT = PKG / "ismrm_2027_reliability_gated_tracking_review.pdf"

FIGURE_FILES = {
    "Figure 1": FIG_DIR / "figure1_architecture.png",
    "Figure 2": FIG_DIR / "figure2_trackrad_overlay_panel.png",
}


def _styles():
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle("Title", parent=base["Title"], fontName="Helvetica-Bold", fontSize=20, leading=24, textColor=colors.HexColor("#1F4D78"), alignment=0, spaceAfter=4),
        "subtitle": ParagraphStyle("Subtitle", parent=base["Normal"], fontName="Helvetica", fontSize=9, leading=12, textColor=colors.HexColor("#5F6B7A"), spaceAfter=10),
        "h1": ParagraphStyle("Heading1", parent=base["Heading1"], fontName="Helvetica-Bold", fontSize=14, leading=17, textColor=colors.HexColor("#2E74B5"), spaceBefore=10, spaceAfter=5),
        "h2": ParagraphStyle("Heading2", parent=base["Heading2"], fontName="Helvetica-Bold", fontSize=11, leading=14, textColor=colors.HexColor("#2E74B5"), spaceBefore=8, spaceAfter=4),
        "body": ParagraphStyle("Body", parent=base["BodyText"], fontName="Helvetica", fontSize=9.5, leading=12, textColor=colors.HexColor("#1F2933"), spaceAfter=5),
        "small": ParagraphStyle("Small", parent=base["BodyText"], fontName="Helvetica", fontSize=8, leading=10, textColor=colors.HexColor("#5F6B7A"), spaceAfter=4),
        "caption": ParagraphStyle("Caption", parent=base["BodyText"], fontName="Helvetica", fontSize=8, leading=10, textColor=colors.HexColor("#5F6B7A"), spaceAfter=6),
        "callout": ParagraphStyle("Callout", parent=base["BodyText"], fontName="Helvetica", fontSize=9, leading=12, textColor=colors.HexColor("#1F2933"), borderPadding=7, backColor=colors.HexColor("#F4F6F9"), spaceAfter=10),
        "ref": ParagraphStyle("Reference", parent=base["BodyText"], fontName="Helvetica", fontSize=7.6, leading=9.2, leftIndent=14, firstLineIndent=-14, spaceAfter=2),
    }


def _inline_md(text: str) -> str:
    text = html.escape(text)
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    text = text.replace("&lt;", "<").replace("&gt;", ">")
    return text


def _p(text: str, style: ParagraphStyle) -> Paragraph:
    return Paragraph(_inline_md(text), style)


def _parse_markdown(path: Path) -> dict:
    lines = path.read_text(encoding="utf-8").splitlines()
    title = ""
    sections: dict[str, list[str]] = {}
    order: list[str] = []
    table_title = ""
    table_rows: list[list[str]] = []
    current = None
    in_table = False
    for line in lines:
        raw = line.rstrip()
        if raw.startswith("# "):
            title = raw[2:].strip()
            current = None
            in_table = False
        elif raw.startswith("## "):
            current = raw[3:].strip()
            order.append(current)
            sections[current] = []
            in_table = current.startswith("Table")
            if in_table:
                table_title = current
        elif current:
            if in_table and raw.startswith("|"):
                cells = [c.strip() for c in raw.strip("|").split("|")]
                if cells and not all(set(c) <= {"-", ":"} for c in cells):
                    table_rows.append(cells)
            elif not in_table:
                sections[current].append(raw)
    return {"title": title, "sections": sections, "order": order, "table_title": table_title, "table_rows": table_rows}


def _paragraphs(section_lines: list[str]) -> list[str]:
    paras = []
    buf = []
    for line in section_lines:
        if not line.strip():
            if buf:
                paras.append(" ".join(buf).strip())
                buf = []
        else:
            buf.append(line.strip())
    if buf:
        paras.append(" ".join(buf).strip())
    return paras


def _metrics_table(rows: list[list[str]], styles):
    data = [[_p(c, styles["small"]) for c in row] for row in rows]
    table = Table(data, colWidths=[1.80 * inch, 0.35 * inch, 0.60 * inch, 0.65 * inch, 0.70 * inch, 0.70 * inch, 0.75 * inch, 0.65 * inch, 0.65 * inch])
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#F2F4F7")),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#9AA4B2")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ALIGN", (1, 0), (-1, -1), "CENTER"),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    return table


def _figure(path: Path, width: float, caption: str, styles):
    from PIL import Image as PILImage
    with PILImage.open(path) as pil_img:
        aspect = pil_img.height / pil_img.width
    img = Image(str(path), width=width, height=width * aspect)
    return KeepTogether([img, _p(caption, styles["caption"])])


def _footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#5F6B7A"))
    canvas.drawString(inch, 0.55 * inch, "ISMRM 2027 review draft")
    canvas.drawRightString(letter[0] - inch, 0.55 * inch, f"Page {doc.page}")
    canvas.restoreState()


def _figure_captions(parsed: dict) -> dict[str, str]:
    captions = {}
    for para in _paragraphs(parsed["sections"].get("Figure Captions", [])):
        plain = para.replace("**", "")
        if plain.startswith("Figure 1."):
            captions["Figure 1"] = para
        elif plain.startswith("Figure 2."):
            captions["Figure 2"] = para
    return captions


def build() -> None:
    parsed = _parse_markdown(MD_PATH)
    styles = _styles()
    doc = SimpleDocTemplate(str(OUT), pagesize=letter, rightMargin=0.78 * inch, leftMargin=0.78 * inch, topMargin=0.75 * inch, bottomMargin=0.75 * inch)
    story = []
    story.append(_p(parsed["title"], styles["title"]))
    story.append(_p("ISMRM 2027 standard abstract review draft | Authors and affiliations TBD", styles["subtitle"]))
    story.append(_p("<b>Contribution.</b> ReGate-Track adds CRM-guided SMA/MemGate and CFG-controlled Zero-Fallback to a fine-tuned SAM2/MedSAM2 Base-Tracker for causal online MR-linac target tracking.", styles["callout"]))

    for section in ["Synopsis", "Introduction", "Materials and Methods", "Results"]:
        story.append(_p(section, styles["h1"]))
        for para in _paragraphs(parsed["sections"].get(section, [])):
            story.append(_p(para, styles["body"]))

    if parsed["table_rows"]:
        story.append(_p(parsed["table_title"], styles["h2"]))
        story.append(_metrics_table(parsed["table_rows"], styles))
        story.append(Spacer(1, 6))
        story.append(_p("Note. CD denotes center distance. Distance metrics are reported in mm using in-plane spacing interpretation. Runtime will be finalized after same-hardware remeasurement.", styles["small"]))

    captions = _figure_captions(parsed)
    story.append(PageBreak())
    story.append(_p("Figures", styles["h1"]))
    for key, width in [("Figure 1", 6.25 * inch), ("Figure 2", 5.55 * inch)]:
        if key in captions and FIGURE_FILES[key].exists():
            story.append(_figure(FIGURE_FILES[key], width, captions[key], styles))
            story.append(Spacer(1, 8))

    story.append(PageBreak())
    for section in ["Discussion", "Conclusion"]:
        story.append(_p(section, styles["h1"]))
        for para in _paragraphs(parsed["sections"].get(section, [])):
            story.append(_p(para, styles["body"]))

    story.append(_p("References", styles["h1"]))
    for para in _paragraphs(parsed["sections"].get("References", [])):
        story.append(_p(para, styles["ref"]))

    doc.build(story, onFirstPage=_footer, onLaterPages=_footer)
    print(OUT)


if __name__ == "__main__":
    build()
