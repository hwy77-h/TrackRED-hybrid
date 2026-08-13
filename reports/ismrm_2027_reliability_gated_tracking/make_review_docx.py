from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
PKG = ROOT / "reports" / "ismrm_2027_reliability_gated_tracking"
FIG_DIR = PKG / "figures"
MD_PATH = PKG / "abstract_ismrm_ready_draft.md"
OUT = PKG / "ismrm_2027_reliability_gated_tracking_review.docx"


def _pandoc() -> str:
    exe = shutil.which("pandoc")
    if not exe:
        raise RuntimeError("pandoc was not found on PATH")
    return exe


def _build_markdown_for_word() -> str:
    text = MD_PATH.read_text(encoding="utf-8")
    text = text.replace("## Figure Captions", "## Figures")
    lines = []
    in_figures = False
    for line in text.splitlines():
        if line == "## Figures":
            in_figures = True
            lines.append(line)
            lines.append("")
            lines.append(f"![Figure 1 architecture]({(FIG_DIR / 'figure1_architecture.png').as_posix()})")
            lines.append("")
            continue
        if in_figures and line.startswith("**Figure 1."):
            lines.append(line)
            lines.append("")
            continue
        if in_figures and line.startswith("**Figure 2."):
            lines.append(f"![Figure 2 representative cases]({(FIG_DIR / 'figure2_trackrad_overlay_panel.png').as_posix()})")
            lines.append("")
            lines.append(line)
            lines.append("")
            continue
        lines.append(line)
    return "\n".join(lines) + "\n"


def build() -> None:
    with tempfile.TemporaryDirectory() as td:
        tmp_md = Path(td) / "review_source.md"
        tmp_md.write_text(_build_markdown_for_word(), encoding="utf-8")
        subprocess.run([_pandoc(), str(tmp_md), "-o", str(OUT)], check=True)
    print(OUT)


if __name__ == "__main__":
    build()
