# SENTRY-Style Agreement Analyzer

## Setup

- TrackRAD1st predictions: `F:\2026summer实习\TrackRAD\TrackRAD-ZeroTune\outputs_trackrad1st_full_cuda`
- ZeroTune predictions: `F:\2026summer实习\TrackRAD\TrackRAD-ZeroTune\outputs_labeled_eval_full_cuda_relocation`
- Optional Hybrid predictions: `F:\2026summer实习\TrackRAD\TrackRAD-ZeroTune-hybrid\outputs_hybrid_trackrad1st_gate`
- Dataset root: `G:\dataset`
- Frame CSV: `reports\sentry_agreement_smoke_frames.csv`
- Case CSV: `reports\sentry_agreement_smoke_cases.csv`

The analyzer is diagnostic only. It reads cached predictions and ground truth, then measures whether agreement, center gap, area mismatch, and temporal breaks can identify frames where TrackRAD1st should be reviewed or replaced by ZeroTune.

## Frame-Weighted Summary

| Frames | TrackRAD1st Dice | ZeroTune Dice | TrackRAD1st CD | ZeroTune CD | Agreement IoU | Center Gap |
|---:|---:|---:|---:|---:|---:|---:|
| 605 | 0.6749 | 0.6892 | 61.0486 | 39.7269 | 0.6388 | 25.9539 |

## Agreement Buckets

| Bucket | Frames | TrackRAD1st Dice | ZeroTune Dice | Fallback Target Rate | TrackRAD1st Bad Rate |
|---|---:|---:|---:|---:|---:|
| High agreement | 80 | 0.8678 | 0.8703 | 0.0250 | 0.1125 |
| Low agreement | 123 | 0.1453 | 0.3743 | 0.3902 | 0.9187 |
| SENTRY review rule | 129 | 0.1722 | 0.3877 | 0.3721 | 0.8915 |
| Fallback target oracle | 73 | 0.2959 | 0.8267 | 1.0000 | 1.0000 |

## Candidate Rule Quality

Target definition: `ZeroTune dice - TrackRAD1st dice >= fallback_margin` and TrackRAD1st is bad by dice or center-distance threshold.

| Rule | TP | FP | FN | TN | Precision | Recall | Specificity |
|---|---:|---:|---:|---:|---:|---:|---:|
| SENTRY review rule | 48 | 81 | 25 | 451 | 0.3721 | 0.6575 | 0.8477 |

## Cases With Most Fallback Targets

| Case | Region | Frames | Fallback Target Rate | Review Rate | Agreement IoU | TrackRAD1st Dice | ZeroTune Dice |
|---|---|---:|---:|---:|---:|---:|---:|
| training/A_026 | abdomen | 100 | 0.2700 | 0.5800 | 0.4003 | 0.3985 | 0.4797 |
| testing/A_018 | thorax | 100 | 0.2000 | 0.1300 | 0.7323 | 0.7337 | 0.8432 |
| training/A_013 | thorax | 100 | 0.1600 | 0.1400 | 0.6439 | 0.7167 | 0.7801 |
| testing/C_002 | abdomen | 47 | 0.1064 | 0.1489 | 0.7232 | 0.7610 | 0.7292 |
| testing/B_018 | thorax | 70 | 0.0714 | 0.3143 | 0.5788 | 0.4008 | 0.4174 |
| training/C_016 | thorax | 44 | 0.0000 | 0.2045 | 0.6558 | 0.8833 | 0.7278 |
| testing/C_017 | thorax | 47 | 0.0000 | 0.1064 | 0.7037 | 0.8501 | 0.7618 |
| testing/X_001 | abdomen | 97 | 0.0000 | 0.0103 | 0.7463 | 0.8325 | 0.7771 |

## Cases With Most Review Flags

| Case | Region | Frames | Review Rate | Fallback Target Rate | Agreement IoU | Center Gap |
|---|---|---:|---:|---:|---:|---:|
| training/A_026 | abdomen | 100 | 0.5800 | 0.2700 | 0.4003 | 9.9838 |
| testing/B_018 | thorax | 70 | 0.3143 | 0.0714 | 0.5788 | 21.5498 |
| training/C_016 | thorax | 44 | 0.2045 | 0.0000 | 0.6558 | 4.6980 |
| testing/C_002 | abdomen | 47 | 0.1489 | 0.1064 | 0.7232 | 2.7398 |
| training/A_013 | thorax | 100 | 0.1400 | 0.1600 | 0.6439 | 65.1311 |
| testing/A_018 | thorax | 100 | 0.1300 | 0.2000 | 0.7323 | 60.4339 |
| testing/C_017 | thorax | 47 | 0.1064 | 0.0000 | 0.7037 | 2.7249 |
| testing/X_001 | abdomen | 97 | 0.0103 | 0.0000 | 0.7463 | 1.8059 |

## Interpretation

- High agreement frames are usually safe to accept from TrackRAD1st.
- Low agreement and temporal breaks are useful review signals, but the initial rule is intentionally broad and may over-flag.
- The next hybrid-gate improvement should tune this analyzer-derived rule against the fallback target frames, especially on thorax absence and large center-drift cases.
