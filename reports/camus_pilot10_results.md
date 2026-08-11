# MedSAM2 x Hybrid external evaluation

| Dataset | Method | Frames | Mean Dice | Dice<0.8 | Dice<0.5 |
|---|---:|---:|---:|---:|---:|
| camus | medsam2 | 370 | 0.9453 | 0.0081 | 0.0000 |
| camus | medsam2_hybrid_frozen | 370 | 0.9453 | 0.0081 | 0.0000 |
| camus | sam2 | 370 | 0.9013 | 0.0459 | 0.0000 |

## Pilot setup

- Official CAMUS test split, first 10 patients.
- Two views per patient: 2CH and 4CH.
- Target: left-ventricular cavity.
- Only frame 0 ground truth was used as the prompt; the remaining labels were used only for evaluation.
- Total scored frames: 370. Prompt frames were excluded.
- Hybrid thresholds were selected on a separate 10-patient validation subset and then frozen.

## Interpretation

- MedSAM2 outperformed raw SAM2 by 0.0440 mean frame Dice in this pilot.
- The Dice below 0.8 rate fell from 4.59% to 0.81%.
- Frozen Hybrid and MedSAM2 were identical in all reported metrics.
- All 390 propagated/prompt frames were classified Green; no recovery or memory rejection was triggered.
- This pilot verifies the data, model, causal prompting, metric, and live memory-gating pipeline.
- It does not yet demonstrate a Hybrid improvement. Harder cases, additional structures, and a larger validation set are required before making a paper claim.

## Anchor gate follow-up, 2026-07-22

Implemented and tested long-horizon anchor features for the Hybrid safety layer:

- `seed_area_ratio`: current mask area divided by the initial prompt area.
- `anchor_iou`: current mask IoU with the initial prompt mask.
- `anchor_center_jump_normalized`: current centroid motion from the initial prompt, normalized by image diagonal.

A frozen anchor-aware gate was calibrated on the same 10-patient validation subset and rerun on the 10-patient CAMUS test pilot as `hybrid_anchor`.

| Method | Frames | Mean Dice | Worst 10% Dice | Dice<0.8 | Dice<0.5 |
|---|---:|---:|---:|---:|---:|
| hybrid_anchor | 370 | 0.9453 | 0.8670 | 0.0081 | 0.0000 |

Gate result:

- 390/390 prompt and propagated frames were still Green.
- No memory rejection, recovery, or fallback was triggered.
- The logged feature ranges explain why: adjacent-frame IoU stayed very high, with minimum `prev_iou = 0.9546`; normalized center motion from the last admitted mask stayed below `0.0028`; `anchor_iou` stayed at or above `0.5660`; largest-component ratio was always `1.0`.

Conclusion: the previous all-Green result was not caused by missing slow-drift logging. This CAMUS LV pilot subset is too stable to demonstrate a Hybrid gain. The next useful experiment is to mine harder CAMUS cases and include myocardium/left-atrium structures, then recalibrate thresholds on those harder examples.
