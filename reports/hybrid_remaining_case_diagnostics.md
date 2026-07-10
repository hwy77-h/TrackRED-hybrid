# Remaining Hybrid Failure Case Diagnostics

Baseline is formal Hybrid v4: Mean Dice 0.9034, Mean CD 5.1829, HD95 6.7582, MASD 4.8093, Dice < 0.80 cases = 3.

## Source-Switching Headroom

| Case | Region | TrackRAD1st Dice | ZeroTune Dice | Hybrid v4 Dice | Source Oracle Dice | Oracle Gain | Hybrid CD | Source Oracle CD |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| training/A_026 | abdomen | 0.3985 | 0.4797 | 0.4860 | 0.5007 | 0.0147 | 15.1910 | 9.5307 |
| testing/B_018 | thorax | 0.4008 | 0.4174 | 0.4280 | 0.4356 | 0.0076 | 300.7037 | 300.6120 |
| testing/C_002 | abdomen | 0.7610 | 0.7292 | 0.7521 | 0.7824 | 0.0303 | 4.4047 | 3.2666 |

## Local Strategy Simulation

| Case | Local Strategy | Frames | Dice Before | Dice After | CD Before | CD After | Verdict |
|---|---|---|---:|---:|---:|---:|---|
| training/A_026 | abdomen_yellow_zt_larger_moderate | 12,13,14,28,29,30,33,43,44,45 | 0.486 | 0.4936 | 15.191 | 14.9 | Small gain; cannot escape low-score band; not worth as global default. |
| testing/C_002 | abdomen_yellow_zt_larger_moderate | 18,25,34,42,43,46 | 0.7521 | 0.7577 | 4.4047 | 4.2 | Small gain only; still below 0.80. |
| testing/B_018 | mask-source selection oracle | n/a | 0.428 | 0.4356 | 300.7037 | n/a | Mask-only TrackRAD1st/ZeroTune switching cannot solve; both sources hallucinate on many GT-empty frames. |

## Case Notes

### training/A_026
- Both TrackRAD1st and ZeroTune collapse through the long middle/end segment. Even the per-frame oracle over the two cached sources reaches only about 0.5007 Dice.
- A local abdomen Yellow rule that switches to ZeroTune when its mask is moderately larger improves Dice only from 0.4860 to about 0.4936. This is not enough to justify adding a broad default rule.
- Meaningful improvement likely needs a third recovery source: motion/registration from the last valid target, image-based relocation, or a case-specific learned prior.

### testing/B_018
- The dominant error is target absence: many GT-empty frames have both TrackRAD1st and ZeroTune non-empty.
- Because both sources hallucinate together and often agree spatially, TrackRAD1st/ZeroTune mask agreement cannot identify absence reliably.
- A mask-source oracle over TrackRAD1st and ZeroTune is only about 0.4356 Dice, so source switching is effectively exhausted. This case needs image evidence or an explicit thorax absence classifier.

### testing/C_002
- Only a handful of frames are wrong enough to matter. ZeroTune is better on some Yellow frames, but the gain is small: about 0.7521 to 0.7577 in the tested local rule.
- The per-frame source oracle is about 0.7824 Dice, still below 0.80, so cached-source switching alone probably cannot fully fix the case.

## Recommendation

- Keep Hybrid v4 as the main result.
- Do not add the abdomen Yellow local rule as a default; it gives tiny gains and touches many otherwise-good abdomen cases.
- For a v5 research branch, prioritize a new third source or image-evidence module: abdomen relocation/motion recovery for A_026 and explicit thorax absence detection for B_018.
