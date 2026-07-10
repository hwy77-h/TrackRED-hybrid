# Hybrid TrackRAD1st + ZeroTune Gate Report

## Setup

- TrackRAD1st raw prediction dir: `F:\2026summer实习\TrackRAD\TrackRAD-ZeroTune\outputs_trackrad1st_full_cuda`
- ZeroTune fallback prediction dir: `F:\2026summer实习\TrackRAD\TrackRAD-ZeroTune\outputs_labeled_eval_full_cuda_relocation`
- Hybrid output dir: `outputs_hybrid_trackrad1st_gate_v2`
- Dataset root: `G:\dataset`
- Online constraint: per-frame gate uses first label, current TrackRAD1st mask, ZeroTune fallback for the same frame, and prior state only.

## Aggregate Results

| Method | Cases | Mean Dice | Mean Center Distance | Mean HD95 | Mean MASD | Runtime/frame | Dice < 0.80 |
|---|---:|---:|---:|---:|---:|---:|---:|
| TrackRAD1st raw | 88 | 0.8997 | 6.5653 | 8.1407 | 6.2123 | 0.072118 | 6 |
| ZeroTune current | 88 | 0.8842 | 5.3733 | 7.4613 | 4.9534 | 0.144044 | 8 |
| Hybrid TrackRAD1st + gate | 88 | 0.9009 | 5.8392 | 7.4108 | 5.4557 | 0.033376 | 5 |

## Hybrid Gate Ratios

| Cases | Accepted TrackRAD1st | Fallback ZeroTune | Green | Yellow | Red |
|---:|---:|---:|---:|---:|---:|
| 88 | 0.9481 | 0.0387 | 0.8048 | 0.1566 | 0.0386 |

## Smoke Failure Cases

| Case | Region | TrackRAD1st Dice | ZeroTune Dice | Hybrid Dice | Hybrid CD | Fallback | Red | Yellow |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| training/A_013 | thorax | 0.7167 | 0.7801 | 0.7169 | 70.3142 | 0.0000 | 0.0000 | 0.0500 |
| training/A_026 | abdomen | 0.3985 | 0.4797 | 0.4860 | 15.1910 | 0.5600 | 0.5600 | 0.1000 |
| training/C_016 | thorax | 0.8833 | 0.7278 | 0.7697 | 4.4027 | 0.1364 | 0.1364 | 0.5227 |
| testing/A_018 | thorax | 0.7337 | 0.8432 | 0.8432 | 5.9489 | 0.1200 | 0.1100 | 0.8300 |
| testing/B_018 | thorax | 0.4008 | 0.4174 | 0.4280 | 300.7037 | 0.3000 | 0.3000 | 0.2857 |
| testing/C_002 | abdomen | 0.7610 | 0.7292 | 0.7521 | 4.4047 | 0.0851 | 0.0851 | 0.4255 |
| testing/C_017 | thorax | 0.8501 | 0.7618 | 0.8223 | 1.8407 | 0.1489 | 0.1489 | 0.2553 |
| testing/X_001 | abdomen | 0.8325 | 0.7771 | 0.8331 | 1.4886 | 0.0000 | 0.0000 | 0.1134 |

## Notes

- Green TrackRAD1st frames update stable history.
- Yellow TrackRAD1st frames are emitted but do not update stable history.
- Red TrackRAD1st frames fall back to ZeroTune prediction for the same frame.
- Thorax Red frames keep ZeroTune empty output when TrackRAD1st is non-empty and ZeroTune is empty, treating it as target absence.
