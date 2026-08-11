# Hybrid TrackRAD1st + ZeroTune Gate Report

## Setup

- TrackRAD1st raw prediction dir: `F:\2026summer实习\TrackRAD\TrackRAD-ZeroTune\outputs_trackrad1st_full_cuda`
- ZeroTune fallback prediction dir: `F:\2026summer实习\TrackRAD\TrackRAD-ZeroTune\outputs_labeled_eval_full_cuda_relocation`
- Hybrid output dir: `outputs_hybrid_trackrad1st_gate_v5_smoke`
- Dataset root: `G:\dataset`
- Online constraint: per-frame gate uses first label, current TrackRAD1st mask, ZeroTune fallback for the same frame, and prior state only.

## Aggregate Results

| Method | Cases | Mean Dice | Mean Center Distance | Mean HD95 | Mean MASD | Runtime/frame | Dice < 0.80 |
|---|---:|---:|---:|---:|---:|---:|---:|
| TrackRAD1st raw | 2 | 0.5798 | 7.4553 | 9.6234 | 4.3905 | 0.069230 | 2 |
| ZeroTune current | 2 | 0.6045 | 9.7310 | 12.3369 | 6.1956 | 0.212813 | 2 |
| Hybrid TrackRAD1st + gate | 2 | 0.6242 | 9.4878 | 11.7347 | 5.7963 | 0.033551 | 2 |

## Hybrid Gate Ratios

| Cases | Accepted TrackRAD1st | Fallback ZeroTune | Green | Yellow | Red |
|---:|---:|---:|---:|---:|---:|
| 2 | 0.6774 | 0.3069 | 0.4147 | 0.2628 | 0.3226 |

## Smoke Failure Cases

| Case | Region | TrackRAD1st Dice | ZeroTune Dice | Hybrid Dice | Hybrid CD | Fallback | Red | Yellow |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| training/A_026 | abdomen | 0.3985 | 0.4797 | 0.4870 | 15.0148 | 0.5500 | 0.5600 | 0.1000 |
| testing/C_002 | abdomen | 0.7610 | 0.7292 | 0.7615 | 3.9608 | 0.0638 | 0.0851 | 0.4255 |

## Notes

- Green TrackRAD1st frames update stable history.
- Yellow TrackRAD1st frames are emitted but do not update stable history, unless thorax ZeroTune empty evidence triggers absence.
- Red TrackRAD1st frames fall back to ZeroTune prediction for the same frame.
- Thorax Red frames keep ZeroTune empty output when TrackRAD1st is non-empty and ZeroTune is empty, treating it as target absence.
- Thorax Yellow frames can also accept ZeroTune empty output after the configured consecutive empty evidence.
- Thorax Green/Yellow/Red frames can accept ZeroTune empty output after a longer consecutive empty run.
- Thorax Red fallback can be rejected when ZeroTune strongly disagrees with the TrackRAD1st mask.
