from __future__ import annotations

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


ROOT = Path(__file__).resolve().parents[2]
PKG = ROOT / "reports" / "ismrm_2027_reliability_gated_tracking"
FIG_DIR = PKG / "figures"
OUT = PKG / "ismrm_2027_reliability_gated_tracking_review.pdf"


def _styles():
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "Title",
            parent=base["Title"],
            fontName="Helvetica-Bold",
            fontSize=20,
            leading=24,
            textColor=colors.HexColor("#1F4D78"),
            alignment=TA_LEFT,
            spaceAfter=4,
        ),
        "subtitle": ParagraphStyle(
            "Subtitle",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=9,
            leading=12,
            textColor=colors.HexColor("#5F6B7A"),
            spaceAfter=10,
        ),
        "h1": ParagraphStyle(
            "Heading1",
            parent=base["Heading1"],
            fontName="Helvetica-Bold",
            fontSize=14,
            leading=17,
            textColor=colors.HexColor("#2E74B5"),
            spaceBefore=10,
            spaceAfter=5,
        ),
        "h2": ParagraphStyle(
            "Heading2",
            parent=base["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=11,
            leading=14,
            textColor=colors.HexColor("#2E74B5"),
            spaceBefore=8,
            spaceAfter=4,
        ),
        "body": ParagraphStyle(
            "Body",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=9.5,
            leading=12,
            textColor=colors.HexColor("#1F2933"),
            spaceAfter=5,
        ),
        "small": ParagraphStyle(
            "Small",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=8,
            leading=10,
            textColor=colors.HexColor("#5F6B7A"),
            spaceAfter=4,
        ),
        "caption": ParagraphStyle(
            "Caption",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=8,
            leading=10,
            textColor=colors.HexColor("#5F6B7A"),
            spaceAfter=6,
        ),
        "callout": ParagraphStyle(
            "Callout",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=9,
            leading=12,
            textColor=colors.HexColor("#1F2933"),
            borderPadding=7,
            backColor=colors.HexColor("#F4F6F9"),
            spaceAfter=10,
        ),
        "ref": ParagraphStyle(
            "Reference",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=7.6,
            leading=9.2,
            leftIndent=14,
            firstLineIndent=-14,
            spaceAfter=2,
        ),
    }


def _p(text: str, style: ParagraphStyle) -> Paragraph:
    return Paragraph(text.replace("&", "&amp;"), style)


def _metrics_table(styles):
    headers = ["Method", "N", "Dice", "CD (mm)", "HD95 (mm)", "MASD (mm)", "Low-Dice", "Raw", "Corr."]
    rows = [
        ["Raw fine-tuned tracker", "88", "0.8997", "6.5653", "8.1407", "6.2123", "6", "-", "-"],
        ["ZeroTune current", "88", "0.8842", "5.3733", "7.4613", "4.9534", "8", "-", "-"],
        ["Reliability-gated hybrid", "88", "0.9035", "5.1758", "6.7514", "4.8045", "3", "0.9486", "0.0383"],
    ]
    data = [[_p(h, styles["small"]) for h in headers]]
    data.extend([[_p(c, styles["small"]) for c in row] for row in rows])
    table = Table(data, colWidths=[1.80 * inch, 0.35 * inch, 0.60 * inch, 0.65 * inch, 0.70 * inch, 0.70 * inch, 0.75 * inch, 0.65 * inch, 0.65 * inch])
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#F2F4F7")),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#9AA4B2")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("ALIGN", (1, 0), (-1, -1), "CENTER"),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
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


def build() -> None:
    styles = _styles()
    doc = SimpleDocTemplate(
        str(OUT),
        pagesize=letter,
        rightMargin=0.78 * inch,
        leftMargin=0.78 * inch,
        topMargin=0.75 * inch,
        bottomMargin=0.75 * inch,
    )
    story = []
    story.append(_p("Reliability-Gated Online Target Tracking for MRI-Guided Radiotherapy", styles["title"]))
    story.append(_p("ISMRM 2027 standard abstract review draft | Authors and affiliations TBD", styles["subtitle"]))
    story.append(
        _p(
            "<b>Contribution.</b> A causal reliability layer around a fine-tuned SAM2/MedSAM2-style tracker, using reliability monitoring, memory admission, and catastrophic-only correction for online MR-linac target tracking.",
            styles["callout"],
        )
    )
    sections = [
        (
            "Synopsis",
            "Online target tracking is important for MRI-guided radiotherapy, but strong segmentation trackers may still produce drift, mask collapse, or hallucination. We propose a conservative reliability-gated tracking framework built around a fine-tuned SAM2/MedSAM2-style tracker. The framework uses causal temporal and shape cues to monitor mask reliability, regulate memory updates, and restrict correction to high-confidence catastrophic failures. In a local TrackRAD labeled evaluation, the reliability-gated hybrid preserved the raw tracker output for most frames while reducing low-Dice cases and improving center and surface distance metrics. These results support reliability-aware tracking as an interpretable online safety layer for MR-guided treatment workflows.",
        ),
        (
            "Introduction",
            "MRI-guided radiotherapy and MR-linac systems enable repeated imaging during treatment, creating an opportunity for online target tracking and motion-aware guidance [4,5]. Foundation-model-based segmentation trackers can propagate a first-frame target annotation through MR image sequences with strong average accuracy [1-3]. However, online treatment workflows also require reliability: an algorithm should detect unstable masks, avoid propagating corrupted memory, and handle rare failures such as target hallucination or mask collapse. We propose a conservative reliability-gated framework for online MR-linac target segmentation.",
        ),
        (
            "Materials and Methods",
            "The framework receives a 2D MR-linac image sequence and a binary target mask on the first frame. A fine-tuned SAM2/MedSAM2-style tracker generates the primary mask sequence, while ZeroTune is used only as a same-frame backup candidate for fallback and absence handling. For each subsequent frame, the reliability monitor evaluates current and historical mask consistency using only causal information, including area consistency, previous-frame overlap, center displacement, component structure, seed-area consistency, and consecutive warning state. Thresholds were set on labeled development and failure-analysis cases using non-parametric quantiles plus conservative safety margins, then held fixed for causal test-time inference. Reliable frames are emitted and written to stable history; correction or absence handling is triggered only when multiple cues indicate catastrophic failure.",
        ),
        (
            "Results",
            "On the local TrackRAD 88-case evaluation, the reliability-gated hybrid improved mean Dice from 0.8997 to 0.9035 compared with the raw fine-tuned tracker and reduced Dice < 0.80 cases from 6 to 3. Center distance improved from 6.5653 to 5.1758 mm, HD95 from 8.1407 to 6.7514 mm, and MASD from 6.2123 to 4.8045 mm. The accepted raw-tracker ratio was 0.9486, while correction/fallback was limited to 0.0383 of frames. Existing local timing logs indicate 0.0327 s/frame for the reliability-gated hybrid; final throughput will be remeasured under identical hardware before submission.",
        ),
    ]
    for title, text in sections:
        story.append(_p(title, styles["h1"]))
        story.append(_p(text, styles["body"]))
    story.append(_p("Table 1. Local TrackRAD labeled evaluation", styles["h2"]))
    story.append(_metrics_table(styles))
    story.append(Spacer(1, 6))
    story.append(_p("Note. CD denotes center distance. In-plane MHA spacing was 1.0 x 1.0 mm for 87/88 TrackRAD cases and 0.998901 x 0.998901 mm for one case; distance metrics are therefore reported in mm after in-plane spacing interpretation. Runtime will be added after same-hardware remeasurement.", styles["small"]))
    story.append(PageBreak())
    story.append(_p("Figures", styles["h1"]))
    story.append(
        _figure(
            FIG_DIR / "figure1_reliability_gated_pipeline.png",
            6.1 * inch,
            "<b>Figure 1.</b> Reliability-gated online MR-linac target tracking framework. A fine-tuned SAM2/MedSAM2-style tracker generates the primary mask. A causal reliability monitor routes reliable frames to memory update, treats uncertain frames with selective memory admission, and restricts correction or absence handling to high-confidence catastrophic failures.",
            styles,
        )
    )
    story.append(Spacer(1, 8))
    story.append(
        _figure(
            FIG_DIR / "figure2_trackrad_overlay_panel.png",
            5.55 * inch,
            "<b>Figure 2.</b> Representative MR-linac tracking cases. Temporal windows compare raw tracker and reliability-gated outputs at t-2, t, and t+2 around selected failure frames. Ground truth contours are overlaid in green, raw tracker contours in red, and gated contours in blue; red dashed boxes mark hallucinated or degraded mask regions.",
            styles,
        )
    )
    story.append(PageBreak())
    story.append(_p("Discussion", styles["h1"]))
    story.append(
        _p(
            "The results suggest that reliability gating can provide an interpretable safety layer around strong foundation-model trackers. The key design choice is conservative intervention: most abnormal frames should be observed or handled through memory admission rather than immediately replaced. This is relevant for MR-guided radiotherapy, where false-positive correction may be harmful and online methods cannot use future frames.",
            styles["body"],
        )
    )
    story.append(_p("Conclusion", styles["h1"]))
    story.append(
        _p(
            "A conservative reliability gate can augment SAM2/MedSAM2-style MR-linac target tracking by regulating memory updates and limiting correction to high-confidence failures. This provides an interpretable causal safety layer for online MRI-guided radiotherapy tracking.",
            styles["body"],
        )
    )
    story.append(_p("Advisor Feedback Decisions", styles["h1"]))
    for q in [
        "Keep MRI-Guided Radiotherapy in the title and mention MR-linac systems explicitly in the Synopsis/Introduction.",
        "Move CAMUS out of the main abstract claim; keep it as internal supporting material only if space allows.",
        "Add runtime/fps after same-hardware remeasurement; current local timing is noted only as preliminary.",
        "TrackRAD references [4] and [5] are retained as the primary dataset/challenge citations.",
    ]:
        story.append(_p("- " + q, styles["body"]))
    story.append(_p("References", styles["h1"]))
    refs = [
        "Kirillov A, Mintun E, Ravi N, et al. Segment Anything. arXiv:2304.02643, 2023.",
        "Ravi N, Gabeur V, Hu YT, et al. SAM 2: Segment Anything in Images and Videos. arXiv:2408.00714, 2024.",
        "Ma J, He Y, Li F, Han L, You C, Wang B. Segment anything in medical images. Nature Communications. 2024;15:654.",
        "Wang Y, Fan Y, Zhao Y, et al. TrackRAD2025 challenge dataset: real-time tumor tracking for MRI-guided radiotherapy. Medical Physics. 2025.",
        "Blocker TJ, Gorts PAW, Wang Y, et al. MRIgRT real-time target tracking: TrackRAD2025 challenge report. Medical Image Analysis. 2026;112:104134.",
    ]
    for i, ref in enumerate(refs, 1):
        story.append(_p(f"{i}. {ref}", styles["ref"]))
    doc.build(story, onFirstPage=_footer, onLaterPages=_footer)
    print(OUT)


if __name__ == "__main__":
    build()
