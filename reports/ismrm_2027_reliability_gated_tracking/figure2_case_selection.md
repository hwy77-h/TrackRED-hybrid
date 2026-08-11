# Figure 2 Case Selection

This file selects TrackRAD qualitative cases for the ISMRM abstract figure. The goal is not to show every version, but to explain why a reliability gate is useful and why conservative correction is safer than aggressive fallback.

## Recommended Final 3-Case Panel

| Priority | Case | Region | Raw Dice | ZeroTune Dice | Hybrid Dice | Fallback Ratio | Red | Yellow | Why include |
|---:|---|---|---:|---:|---:|---:|---:|---:|---|
| 1 | training/A_013 | thorax | 0.7167 | 0.7801 | 0.8269 | 0.1100 | 0.1000 | 0.0500 | Strong improvement; good example for hallucination/absence-aware safety behavior. |
| 2 | testing/A_018 | thorax | 0.7337 | 0.8432 | 0.8432 | 0.1200 | 0.1100 | 0.8300 | Clean rescue case; shows high uncertainty tracking where fallback agrees with improved output. |
| 3 | testing/C_017 | thorax | 0.8501 | 0.7618 | 0.8223 | 0.1489 | 0.1489 | 0.2553 | Boundary case; shows why aggressive fallback can hurt a strong raw tracker and motivates conservative correction. |

## Optional Backup Cases

| Case | Region | Raw Dice | ZeroTune Dice | Hybrid Dice | Why keep as backup |
|---|---|---:|---:|---:|---|
| training/C_016 | thorax | 0.8833 | 0.7278 | 0.8798 | Strong raw tracker; useful to show fallback should be limited. |
| testing/C_002 | abdomen | 0.7610 | 0.7292 | 0.7615 | Small improvement; useful as a subtle non-invasive case. |
| training/A_026 | abdomen | 0.3985 | 0.4797 | 0.4870 | Hard failure boundary; useful if discussing limitations, but visually may look poor. |

## Suggested Layout

Use three rows, one per case. Use four columns:

1. MR frame with ground truth.
2. Raw fine-tuned tracker.
3. Aggressive/current fallback hybrid or ZeroTune fallback.
4. Conservative reliability-gated output.

Suggested contour colors:

- Ground truth: green.
- Raw tracker: red.
- Fallback or aggressive hybrid: orange.
- Conservative reliability-gated output: blue.

## Figure Caption Draft

> Representative MR-linac tracking cases. The reliability gate preserves strong raw tracker outputs for most frames while identifying frames that require caution or rare correction. The examples include successful thorax recovery, high-uncertainty target tracking, and a boundary case where excessive fallback can degrade an otherwise strong tracker.

## Next Action Needed

Generate overlay panels for the three priority cases using the same frame index convention and color legend. Prefer frames with visible differences between raw tracker, fallback, and hybrid output, rather than only reporting best Dice frames.

## Generated Assets

- `figures/figure2_trackrad_overlay_panel.png`: 3-case x 4-column overlay panel.
- `figures/figure2_overlay_selection.csv`: selected frames and per-frame Dice values.
- `make_figure2_overlay.py`: reproducible figure-generation script with fixed frame indices.

