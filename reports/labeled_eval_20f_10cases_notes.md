# TrackRAD-ZeroTune labeled evaluation notes

Date: 2026-07-07

## What Was Run

- Dataset root: `G:\dataset`
- Splits requested: training, pre-testing, testing
- Batch: first 10 labeled cases in split order
- Frame limit: first 20 frames per case
- Device: CPU PyTorch environment
- Output: `outputs_labeled_eval_20f_10cases`

## Aggregate Result

- Cases: 10
- Mean Dice: 0.9490
- Mean Center Distance: 1.2442 px
- Mean HD95: 2.6789 px
- Mean runtime: about 0.67 s/frame in this CPU batch
- Mean Green ratio: 0.95

## Lowest-Dice Cases

| Case | Region | Frame rate | Dice | Center distance |
| --- | --- | ---: | ---: | ---: |
| A_010 | abdomen | 8.0 | 0.8662 | 0.7072 px |
| A_012 | thorax | 4.0 | 0.9090 | 0.9677 px |
| A_001 | abdomen | 8.0 | 0.9271 | 2.0710 px |

## Initial Interpretation

A_010 is the first clear failure-analysis target. It has low Dice but small
center error, which suggests boundary or area mismatch rather than gross target
loss. The debug log shows `area_collapse` Red decisions at frames 9 and 10, so
the adaptive gate is detecting instability, but the fallback is not sufficient
to recover Dice fully.

A_012 is the first thorax case in this batch and runs at 4 fps. Its lower Dice
may indicate a domain shift relative to the abdomen-dominated early training
cases, but one thorax example is not enough to conclude this.

## Next Actions

1. Visualize A_010 and A_012 first 20 frames with contours.
2. Compare SAM2 raw branch vs final gated output on these two cases.
3. Run a larger labeled batch once a CUDA PyTorch environment is available.
4. Keep the 477 unlabeled cases separate until first-frame target masks or a
   reliable target initialization strategy are available.
