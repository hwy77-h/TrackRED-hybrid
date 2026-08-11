# Results Summary for ISMRM Draft

## Main TrackRAD Labeled Evaluation

Use this as the primary quantitative table. Values are from the current local labeled evaluation report and should be regenerated once the final frozen method is selected. A CSV version is saved as `final_trackrad_table.csv`.

| Method | Cases | Mean Dice | Center Distance | HD95 | MASD | Dice < 0.80 | Accepted Raw | Correction/Fallback | Paper Role |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Raw fine-tuned tracker | 88 | 0.8997 | 6.5653 | 8.1407 | 6.2123 | 6 | - | - | Primary baseline |
| ZeroTune current | 88 | 0.8842 | 5.3733 | 7.4613 | 4.9534 | 8 | - | - | Classical/safety fallback baseline |
| Reliability-gated hybrid | 88 | 0.9035 | 5.1758 | 6.7514 | 4.8045 | 3 | 0.9486 | 0.0383 | Main current local result |
| Conservative online v1.1 tracker | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | Final frozen method candidate |

## Intervention Ratios

| Cases | Accepted raw tracker | Fallback/correction | Green | Yellow | Red |
|---:|---:|---:|---:|---:|---:|
| 88 | 0.9486 | 0.0383 | 0.8034 | 0.1564 | 0.0403 |

## ISMRM Interpretation

- The hybrid should be described as a reliability layer around a strong tracker, not as a replacement backbone.
- The high accepted raw-tracker ratio supports the non-invasive design claim.
- The lower low-Dice count supports the robustness claim on the labeled TrackRAD set.
- Runtime/frame should be treated cautiously unless measured under identical hardware conditions.

## Representative TrackRAD Failure Cases

Use these cases for qualitative panels if visual assets are available or can be generated:

| Case | Region | Raw Dice | ZeroTune Dice | Hybrid Dice | Suggested role |
|---|---|---:|---:|---:|---|
| training/A_013 | thorax | 0.7167 | 0.7801 | 0.8269 | target absence / hallucination control |
| training/A_026 | abdomen | 0.3985 | 0.4797 | 0.4870 | hard failure boundary |
| testing/A_018 | thorax | 0.7337 | 0.8432 | 0.8432 | successful safety intervention |
| testing/C_017 | thorax | 0.8501 | 0.7618 | 0.8223 | over-intervention caution |

## CAMUS Supporting Analysis

CAMUS should be framed as an external reliability sanity check, not the main performance claim.

| Method | Frames | Mean Dice | Dice < 0.8 | Dice < 0.5 | Interpretation |
|---|---:|---:|---:|---:|---|
| MedSAM2 baseline | 402 | 0.9218 | 0.0398 | 0.0000 | strong external baseline |
| Raw SAM2 | 402 | 0.8722 | 0.1692 | 0.0025 | weaker fallback candidate |
| Hybrid old memory block | 402 | 0.9212 | 0.0423 | 0.0000 | slight degradation from over-blocking |
| Hybrid selective Yellow memory | 402 | 0.9218 | 0.0398 | 0.0000 | preserves baseline; supports conservative policy |

## Claims That Are Safe

- Reliability states provide useful observability for online tracking.
- Aggressive fallback or broad memory blocking can harm strong tracker performance.
- Conservative correction and selective memory admission better match hidden/generalization stability.

## Claims To Avoid

- Do not claim broad external superiority over MedSAM2 based on CAMUS hard3.
- Do not claim clinical readiness.
- Do not imply hidden-set tuning or cached predictions.
