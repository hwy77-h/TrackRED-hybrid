# Hybrid TrackRAD1st + ZeroTune Gate Report

## Setup

- TrackRAD1st raw prediction dir: `F:\2026summer实习\TrackRAD\TrackRAD-ZeroTune\outputs_trackrad1st_full_cuda`
- ZeroTune fallback prediction dir: `F:\2026summer实习\TrackRAD\TrackRAD-ZeroTune\outputs_labeled_eval_full_cuda_relocation`
- Hybrid output dir: `outputs_hybrid_trackrad1st_gate_v4_smoke`
- Dataset root: `G:\dataset`
- Online constraint: per-frame gate uses first label, current TrackRAD1st mask, ZeroTune fallback for the same frame, and prior state only.

## Aggregate Results

| Method | Cases | Mean Dice | Mean Center Distance | Mean HD95 | Mean MASD | Runtime/frame | Dice < 0.80 |
|---|---:|---:|---:|---:|---:|---:|---:|
| TrackRAD1st raw | 4 | 0.6109 | 83.7101 | 85.2900 | 82.1277 | 0.071820 | 3 |
| ZeroTune current | 4 | 0.5885 | 81.2917 | 83.1848 | 79.2059 | 0.209389 | 4 |
| Hybrid TrackRAD1st + gate | 4 | 0.6365 | 80.3487 | 81.9946 | 78.4034 | 0.028144 | 3 |

## Hybrid Gate Ratios

| Cases | Accepted TrackRAD1st | Fallback ZeroTune | Green | Yellow | Red |
|---:|---:|---:|---:|---:|---:|
| 4 | 0.7424 | 0.2405 | 0.3905 | 0.3278 | 0.2817 |

## Smoke Failure Cases

| Case | Region | TrackRAD1st Dice | ZeroTune Dice | Hybrid Dice | Hybrid CD | Fallback | Red | Yellow |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| training/A_026 | abdomen | 0.3985 | 0.4797 | 0.4860 | 15.1910 | 0.5600 | 0.5600 | 0.1000 |
| training/C_016 | thorax | 0.8833 | 0.7278 | 0.8798 | 1.0953 | 0.0455 | 0.1818 | 0.5000 |
| testing/B_018 | thorax | 0.4008 | 0.4174 | 0.4280 | 300.7037 | 0.2714 | 0.3000 | 0.2857 |
| testing/C_002 | abdomen | 0.7610 | 0.7292 | 0.7521 | 4.4047 | 0.0851 | 0.0851 | 0.4255 |

## Notes

- Green TrackRAD1st frames update stable history.
- Yellow TrackRAD1st frames are emitted but do not update stable history, unless thorax ZeroTune empty evidence triggers absence.
- Red TrackRAD1st frames fall back to ZeroTune prediction for the same frame.
- Thorax Red frames keep ZeroTune empty output when TrackRAD1st is non-empty and ZeroTune is empty, treating it as target absence.
- Thorax Yellow frames can also accept ZeroTune empty output after the configured consecutive empty evidence.
- Thorax Green/Yellow/Red frames can accept ZeroTune empty output after a longer consecutive empty run.
- Thorax Red fallback can be rejected when ZeroTune strongly disagrees with the TrackRAD1st mask.
