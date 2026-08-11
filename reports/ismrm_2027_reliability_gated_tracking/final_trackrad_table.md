# Final TrackRAD Table Draft

This is the current paper-facing TrackRAD result table. The first three rows are ready from the existing local 88-case evaluation. The final conservative online v1.1 row is intentionally marked as pending because it still needs a clean full rerun before it should be used as the frozen ISMRM claim.

| Method | N | Mean Dice | CD (mm) | HD95 (mm) | MASD (mm) | Low-Dice Cases | Raw | Corr./Fallback | Paper Role |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Raw fine-tuned tracker | 88 | 0.8997 | 6.5653 | 8.1407 | 6.2123 | 6 | - | - | Primary baseline |
| ZeroTune current | 88 | 0.8842 | 5.3733 | 7.4613 | 4.9534 | 8 | - | - | Classical/safety fallback baseline |
| Reliability-gated hybrid | 88 | 0.9035 | 5.1758 | 6.7514 | 4.8045 | 3 | 0.9486 | 0.0383 | Main current local result |
| Conservative online v1.1 tracker | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | Final frozen method candidate |

## Unit and Runtime Notes

- Distance metrics are reported as mm for the ISMRM-facing table after in-plane spacing verification.
- Existing local timing logs indicate `0.0327 s/frame` for the reliability-gated hybrid, but final fps/runtime should be remeasured on one fixed GPU before submission.

## Gate Ratios for Current Local Hybrid

| Cases | Accepted Raw Tracker | Correction/Fallback | Green | Yellow | Red |
|---:|---:|---:|---:|---:|---:|
| 88 | 0.9486 | 0.0383 | 0.8034 | 0.1564 | 0.0403 |

## Paper-Safe Interpretation

- The local TrackRAD result supports the reliability-layer story: most frames keep the strong raw tracker output, while only a small fraction are corrected.
- The low correction/fallback ratio helps distinguish the method from aggressive fallback systems.
- The lower Dice < 0.80 count is useful for the robustness claim.
- Before final submission, the conservative online v1.1 method should be rerun on the same 88 cases and either replace or accompany the current local hybrid row.

## Wording To Use

> On the labeled TrackRAD evaluation, the reliability-gated hybrid preserved the strong fine-tuned tracker output for most frames while applying fallback/correction to only 3.83% of frames. This reduced low-Dice cases from 6 to 3 and improved center and surface distance metrics in the local evaluation.

## Wording To Avoid

- Do not call the current local table the final hidden-set result.
- Do not imply the v1.1 conservative online policy has already been fully rerun unless that rerun is completed.
- Distance metrics are reported in mm after checking TrackRAD in-plane MHA spacing: 87/88 cases were 1.0 x 1.0 mm and one case was 0.998901 x 0.998901 mm. Do not overstate runtime/frame unless all rows are remeasured in the same environment.
