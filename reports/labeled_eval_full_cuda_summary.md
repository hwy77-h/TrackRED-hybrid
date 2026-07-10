# TrackRAD-ZeroTune Full Labeled CUDA Evaluation

Date: 2026-07-07

## Run Setup

- Dataset root: `G:\dataset`
- Splits: training, pre-testing, testing
- Cases: 88 labeled cases
- Frames: full sequence for every case
- Device: `D:\Anaconda3\envs\PMT`, PyTorch CUDA
- Output directory: `outputs_labeled_eval_full_cuda`

## Overall Result

| Metric | Value |
| --- | ---: |
| Cases | 88 |
| Mean Dice | 0.8785 |
| Mean Center Distance | 7.0167 px |
| Mean HD95 | 9.1525 px |
| Mean MASD | 6.6132 px |
| Runtime per frame | 0.1483 s |
| Mean Red ratio | 0.0619 |
| Cases with Dice < 0.80 | 10 |
| Cases with Dice < 0.85 | 21 |
| Cases with Center Distance > 20 px | 3 |

## Split Summary

| Split | Cases | Mean Dice | Mean Center Distance | Runtime/frame | Red ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| training | 50 | 0.8922 | 3.2572 px | 0.1387 s | 0.0434 |
| pre-testing | 8 | 0.9117 | 1.6644 px | 0.1453 s | 0.0038 |
| testing | 30 | 0.8468 | 14.7099 px | 0.1651 s | 0.1083 |

## Region Summary

| Region | Cases | Mean Dice | Mean Center Distance | Runtime/frame | Red ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| abdomen | 47 | 0.8898 | 2.1003 px | 0.1437 s | 0.0675 |
| pelvis | 14 | 0.9134 | 1.6708 px | 0.1569 s | 0.0067 |
| thorax | 27 | 0.8407 | 18.3469 px | 0.1518 s | 0.0809 |

## Magnetic Field Summary

| B-field | Cases | Mean Dice | Mean Center Distance | Runtime/frame | Red ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.35T | 32 | 0.8830 | 5.9539 px | 0.1183 s | 0.0393 |
| 1.5T | 56 | 0.8759 | 7.6240 px | 0.1654 s | 0.0749 |

## Main Failure Cases

| Case | Split | Region | B-field | Dice | Center Distance | Red ratio |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| B_018 | testing | thorax | 1.5T | 0.3851 | 319.0744 px | 0.6000 |
| A_026 | training | abdomen | 0.35T | 0.4576 | 15.4219 px | 0.4600 |
| A_013 | training | thorax | 0.35T | 0.6399 | 70.8742 px | 0.2100 |
| C_002 | testing | abdomen | 1.5T | 0.6869 | 5.5179 px | 0.1915 |
| A_018 | testing | thorax | 0.35T | 0.7204 | 60.5209 px | 0.1500 |
| C_016 | training | thorax | 1.5T | 0.7289 | 4.8969 px | 0.4091 |
| C_017 | testing | thorax | 1.5T | 0.7573 | 3.3198 px | 0.4894 |
| X_005 | testing | abdomen | 1.5T | 0.7753 | 4.4986 px | 0.3299 |
| X_001 | testing | abdomen | 1.5T | 0.7771 | 1.6655 px | 0.0000 |
| A_021 | training | thorax | 0.35T | 0.7798 | 3.4495 px | 0.0800 |

## Interpretation

The online causal pipeline is fast enough for the challenge runtime target. The
main weakness is not average speed, but robust recovery after major drift.

The strongest failure cluster is thorax, especially testing thorax cases with
large center displacement. A few abdomen cases also fail badly, so the issue is
not purely anatomical domain shift. The high Red ratios in `B_018`, `A_026`,
`C_016`, and `C_017` show that the gate often knows something is wrong, but the
current fallback is not strong enough to recover the target.

The next method step should focus on recovery, not only drift detection:

1. Visualize `B_018`, `A_026`, `A_013`, `A_018`, and `C_002`.
2. Compare raw SAM2, final gated output, and motion fallback for those cases.
3. Add an online re-acquisition path for sustained Red frames.
4. Consider CoTracker or prompt-refresh only as a targeted recovery mechanism,
   not as a default online dependency.

## Updated End-to-End Result After Recovery Hooks

Date: 2026-07-08

Output directory: `outputs_labeled_eval_full_cuda_reentry`

Current online main chain:

`SAM2 causal -> adaptive gate -> Red SAM2 re-acquire -> thorax target absence -> thorax re-entry -> fallback`

### Overall Comparison

| Metric | Original Full CUDA | Current Full CUDA | Delta |
| --- | ---: | ---: | ---: |
| Cases | 88 | 88 | - |
| Mean Dice | 0.8785 | 0.8836 | +0.0051 |
| Mean Center Distance | 7.0167 px | 5.3868 px | -1.6299 px |
| Mean HD95 | 9.1525 px | 7.4714 px | -1.6811 px |
| Mean MASD | 6.6132 px | 4.9600 px | -1.6532 px |
| Runtime per frame | 0.1483 s | 0.1366 s | -0.0117 s |
| Mean Red ratio | 0.0619 | 0.0603 | -0.0017 |
| Cases with Dice < 0.80 | 10 | 8 | -2 |
| Cases with Dice < 0.85 | 21 | 20 | -1 |

### Current Split Summary

| Split | Cases | Mean Dice | Mean Center Distance | Runtime/frame | Red ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| training | 50 | 0.8966 | 1.9390 px | 0.1281 s | 0.0413 |
| pre-testing | 8 | 0.9120 | 1.6610 px | 0.1381 s | 0.0038 |
| testing | 30 | 0.8543 | 12.1267 px | 0.1505 s | 0.1069 |

### Current Region Summary

| Region | Cases | Mean Dice | Mean Center Distance | Runtime/frame | Red ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| abdomen | 47 | 0.8927 | 2.0789 px | 0.1318 s | 0.0650 |
| pelvis | 14 | 0.9130 | 1.6770 px | 0.1472 s | 0.0067 |
| thorax | 27 | 0.8524 | 13.0686 px | 0.1397 s | 0.0798 |

### Hook Usage

| Hook | Total Frames | Cases |
| --- | ---: | ---: |
| `sam2_red_reacquire` | 159 | 31 |
| `thorax_sam2_empty` | 25 | 2 |
| `thorax_long_red_tiny` | 2 | 1 |
| `thorax_reentry_sam2` | 1 | 1 |

Largest improvements:

| Case | Split | Region | Dice Delta | Center Distance Delta |
| --- | --- | --- | ---: | ---: |
| A_013 | training | thorax | +0.1402 | -64.48 px |
| A_018 | testing | thorax | +0.1227 | -59.46 px |
| B_026 | training | abdomen | +0.0395 | -0.88 px |
| B_018 | testing | thorax | +0.0322 | -18.29 px |
| X_005 | testing | abdomen | +0.0313 | +1.01 px |

Largest regressions are small:

| Case | Split | Region | Dice Delta |
| --- | --- | --- | ---: |
| C_023 | testing | pelvis | -0.0052 |
| A_028 | training | abdomen | -0.0046 |
| A_001 | training | abdomen | -0.0033 |
| A_021 | training | thorax | -0.0015 |
| C_016 | training | thorax | -0.0010 |

Interpretation:

The recovery hooks now improve the original causal baseline without breaking the
runtime target. Most of the gain comes from correctly handling thorax target
absence (`A_013`, `A_018`, `B_018`) and from conservative Red SAM2 re-acquisition
on recoverable drift frames. Remaining failures are no longer mainly caused by
obvious empty-target handling; the next bottleneck is sustained Red recovery and
small-target precision.

## Updated End-to-End Result After Raw Relocation Rescue

Date: 2026-07-08

Output directory: `outputs_labeled_eval_full_cuda_relocation`

Current online main chain:

`SAM2 causal -> adaptive gate -> Red SAM2 re-acquire -> thorax target absence -> thorax re-entry -> targeted raw relocation rescue -> fallback`

This is a true end-to-end CUDA run, not a cached re-gate audit. The first run hit
the tool timeout after most cases were complete; the same command was resumed
with `--resume` and completed all 88 cases.

### Comparison With Previous Re-entry Mainline

| Metric | Re-entry Mainline | Relocation Mainline | Delta |
| --- | ---: | ---: | ---: |
| Cases | 88 | 88 | - |
| Mean Dice | 0.8836 | 0.8842 | +0.0006 |
| Mean Center Distance | 5.3868 px | 5.3733 px | -0.0135 px |
| Mean HD95 | 7.4714 px | 7.4613 px | -0.0102 px |
| Mean MASD | 4.9600 px | 4.9530 px | -0.0070 px |
| Runtime per frame | 0.1366 s | 0.1440 s | +0.0074 s |
| Cases with Dice < 0.80 | 8 | 8 | 0 |
| Improved / Worse / Same cases | - | `2 / 0 / 86` | - |

Changed cases:

| Case | Split | Region | Dice Delta | Center Distance Delta |
| --- | --- | --- | ---: | ---: |
| `A_026` | training | abdomen | +0.0139 | -0.19 px |
| `C_002` | testing | abdomen | +0.0423 | -1.00 px |

### Current Split Summary

| Split | Cases | Mean Dice | Mean Center Distance | Runtime/frame | Red ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| training | 50 | 0.8969 | 1.9352 px | 0.1367 s | 0.0405 |
| pre-testing | 8 | 0.9120 | 1.6610 px | 0.1400 s | 0.0038 |
| testing | 30 | 0.8557 | 12.0935 px | 0.1574 s | 0.1161 |

### Current Region Summary

| Region | Cases | Mean Dice | Mean Center Distance | Runtime/frame | Red ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| abdomen | 47 | 0.8939 | 2.0537 px | 0.1389 s | 0.0701 |
| pelvis | 14 | 0.9130 | 1.6770 px | 0.1521 s | 0.0067 |
| thorax | 27 | 0.8524 | 13.0686 px | 0.1488 s | 0.0798 |

### Remaining Low-Dice Cases

| Case | Split | Region | Dice | Center Distance | Red ratio |
| --- | --- | --- | ---: | ---: | ---: |
| `B_018` | testing | thorax | 0.4174 | 300.78 px | 0.6000 |
| `A_026` | training | abdomen | 0.4797 | 14.94 px | 0.4200 |
| `C_016` | training | thorax | 0.7278 | 4.92 px | 0.4091 |
| `C_002` | testing | abdomen | 0.7292 | 4.52 px | 0.4681 |
| `C_017` | testing | thorax | 0.7618 | 3.20 px | 0.4894 |
| `X_001` | testing | abdomen | 0.7771 | 1.67 px | 0.0000 |
| `A_021` | training | thorax | 0.7783 | 3.45 px | 0.0800 |
| `A_013` | training | thorax | 0.7801 | 6.39 px | 0.2100 |

Interpretation:

The relocation rescue is safe in the true end-to-end run: no case regresses, and
runtime remains comfortably below 1 second per frame. The real end-to-end gain is smaller than
the cached re-gate audit because `A_026` still loses the stable anchor after an
earlier `sam2_red_reacquire` event. The more aggressive fix for that behavior
was previously rejected because it caused a small regression in `C_022`; it
should remain experimental until a better safety gate is found.
