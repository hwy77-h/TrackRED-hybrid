# Hybrid v3 Projection From Cached Frame Analysis

This is a projection, not a formal rerun. The current shell cannot see `G:\dataset`, so this report uses cached per-frame TrackRAD1st/ZeroTune/Hybrid-v1 Dice and center-distance metrics from `reports/sentry_agreement_frame_analysis.csv`.

## Candidate Rule

- Region must be thorax.
- TrackRAD1st current frame is non-empty.
- ZeroTune current frame is empty for at least 3 consecutive frames.
- Output ZeroTune empty and do not update stable history, regardless of Green/Yellow/Red gate color.

## Projected 88-Case Metrics

| Source | Mean Dice | Mean CD | Dice < 0.80 | Touched cases | Touched frames |
|---|---:|---:|---:|---:|---:|
| Cached projection | 0.9020 | 5.2767 | 4 | 2 | 21 |

## Touched Cases

| Case | Region | Frames touched |
|---|---|---:|
| training/A_013 | thorax | 11 |
| testing/A_018 | thorax | 10 |

## Remaining Projected Low-Dice Cases

| Case | Region | Projected Dice | Projected CD |
|---|---|---:|---:|
| training/A_026 | abdomen | 0.4860 | 15.1910 |
| training/C_016 | thorax | 0.7697 | 4.4027 |
| testing/B_018 | thorax | 0.4280 | 300.7037 |
| testing/C_002 | abdomen | 0.7521 | 4.4047 |
