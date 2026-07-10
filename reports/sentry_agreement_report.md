# SENTRY-Style Agreement Analyzer

## Setup

- TrackRAD1st predictions: `F:\2026summer实习\TrackRAD\TrackRAD-ZeroTune\outputs_trackrad1st_full_cuda`
- ZeroTune predictions: `F:\2026summer实习\TrackRAD\TrackRAD-ZeroTune\outputs_labeled_eval_full_cuda_relocation`
- Optional Hybrid predictions: `F:\2026summer实习\TrackRAD\TrackRAD-ZeroTune-hybrid\outputs_hybrid_trackrad1st_gate`
- Dataset root: `G:\dataset`
- Frame CSV: `F:\2026summer实习\TrackRAD\TrackRAD-ZeroTune-hybrid\reports\sentry_agreement_frame_analysis.csv`
- Case CSV: `F:\2026summer实习\TrackRAD\TrackRAD-ZeroTune-hybrid\reports\sentry_agreement_case_summary.csv`

The analyzer is diagnostic only. It reads cached predictions and ground truth, then measures whether agreement, center gap, area mismatch, and temporal breaks can identify frames where TrackRAD1st should be reviewed or replaced by ZeroTune.

## Frame-Weighted Summary

| Frames | TrackRAD1st Dice | ZeroTune Dice | TrackRAD1st CD | ZeroTune CD | Agreement IoU | Center Gap |
|---:|---:|---:|---:|---:|---:|---:|
| 7932 | 0.9008 | 0.8878 | 5.8936 | 4.5328 | 0.8585 | 3.0572 |

## Agreement Buckets

| Bucket | Frames | TrackRAD1st Dice | ZeroTune Dice | Fallback Target Rate | TrackRAD1st Bad Rate |
|---|---:|---:|---:|---:|---:|
| High agreement | 5210 | 0.9335 | 0.9277 | 0.0017 | 0.0140 |
| Low agreement | 138 | 0.2156 | 0.4071 | 0.3623 | 0.8623 |
| SENTRY review rule | 171 | 0.3264 | 0.4841 | 0.3216 | 0.7661 |
| Fallback target oracle | 173 | 0.5509 | 0.8352 | 1.0000 | 1.0000 |

## Candidate Rule Quality

Target definition: `ZeroTune dice - TrackRAD1st dice >= fallback_margin` and TrackRAD1st is bad by dice or center-distance threshold.

| Rule | TP | FP | FN | TN | Precision | Recall | Specificity |
|---|---:|---:|---:|---:|---:|---:|---:|
| SENTRY review rule | 55 | 116 | 118 | 7643 | 0.3216 | 0.3179 | 0.9850 |

## Cases With Most Fallback Targets

| Case | Region | Frames | Fallback Target Rate | Review Rate | Agreement IoU | TrackRAD1st Dice | ZeroTune Dice |
|---|---|---:|---:|---:|---:|---:|---:|
| training/B_007 | abdomen | 92 | 0.3370 | 0.2935 | 0.7599 | 0.7952 | 0.8381 |
| training/A_026 | abdomen | 100 | 0.2700 | 0.5800 | 0.4003 | 0.3985 | 0.4797 |
| testing/A_018 | thorax | 100 | 0.2000 | 0.1300 | 0.7323 | 0.7337 | 0.8432 |
| training/A_013 | thorax | 100 | 0.1600 | 0.1400 | 0.6439 | 0.7167 | 0.7801 |
| training/B_012 | abdomen | 95 | 0.1474 | 0.0000 | 0.8714 | 0.8192 | 0.8366 |
| testing/C_002 | abdomen | 47 | 0.1064 | 0.1489 | 0.7232 | 0.7610 | 0.7292 |
| testing/B_004 | abdomen | 97 | 0.1031 | 0.0000 | 0.7232 | 0.8925 | 0.8229 |
| testing/C_022 | abdomen | 47 | 0.0851 | 0.0000 | 0.7984 | 0.8908 | 0.8750 |
| testing/B_018 | thorax | 70 | 0.0714 | 0.3143 | 0.5788 | 0.4008 | 0.4174 |
| testing/B_013 | thorax | 72 | 0.0694 | 0.0139 | 0.7595 | 0.8574 | 0.8434 |
| training/A_023 | abdomen | 100 | 0.0600 | 0.0000 | 0.8852 | 0.9008 | 0.8973 |
| testing/X_002 | abdomen | 97 | 0.0515 | 0.0000 | 0.7670 | 0.8546 | 0.8214 |

## Cases With Most Review Flags

| Case | Region | Frames | Review Rate | Fallback Target Rate | Agreement IoU | Center Gap |
|---|---|---:|---:|---:|---:|---:|
| training/A_026 | abdomen | 100 | 0.5800 | 0.2700 | 0.4003 | 9.9838 |
| testing/B_018 | thorax | 70 | 0.3143 | 0.0714 | 0.5788 | 21.5498 |
| training/B_007 | abdomen | 92 | 0.2935 | 0.3370 | 0.7599 | 0.9932 |
| training/C_016 | thorax | 44 | 0.2045 | 0.0000 | 0.6558 | 4.6980 |
| testing/C_002 | abdomen | 47 | 0.1489 | 0.1064 | 0.7232 | 2.7398 |
| training/A_013 | thorax | 100 | 0.1400 | 0.1600 | 0.6439 | 65.1311 |
| testing/A_018 | thorax | 100 | 0.1300 | 0.2000 | 0.7323 | 60.4339 |
| testing/C_017 | thorax | 47 | 0.1064 | 0.0000 | 0.7037 | 2.7249 |
| training/B_026 | abdomen | 97 | 0.0619 | 0.0103 | 0.8671 | 1.6084 |
| testing/C_023 | pelvis | 47 | 0.0426 | 0.0000 | 0.7535 | 2.4658 |
| training/A_021 | thorax | 100 | 0.0300 | 0.0300 | 0.6752 | 2.2257 |
| testing/B_013 | thorax | 72 | 0.0139 | 0.0694 | 0.7595 | 1.4689 |

## Interpretation

- High agreement frames are usually safe to accept from TrackRAD1st.
- Low agreement and temporal breaks are useful review signals, but the initial rule is intentionally broad and may over-flag.
- The next hybrid-gate improvement should tune this analyzer-derived rule against the fallback target frames, especially on thorax absence and large center-drift cases.
