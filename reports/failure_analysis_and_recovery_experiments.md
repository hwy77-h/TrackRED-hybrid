# Failure Analysis and Recovery Experiments

Date: 2026-07-07

## Scope

This analysis uses the full 88-case CUDA evaluation in
`outputs_labeled_eval_full_cuda`.

Generated artifacts:

- Failure summaries: `outputs_failure_analysis/failure_case_summary.csv`
- Per-frame failure metrics: `outputs_failure_analysis/<split>/<case>/per_frame_metrics.csv`
- Timeline plots: `outputs_failure_analysis/<split>/<case>/timeline.png`
- Selected contour views: `outputs_failure_analysis/<split>/<case>/selected_frames.png`
- Recovery re-gate experiments:
  - `outputs_regate_recovery_top8`
  - `outputs_regate_yellowstable_top8`
  - `outputs_regate_yellowstable1_top8`
  - `outputs_regate_yellowstable2_top8`
  - `outputs_regate_yellowstable3_full`

## Main Failure Types

### 1. SAM2 usable but gate/fallback rejects it

Representative case: `training/A_026`.

At frames 46-50, raw SAM2 remains close to GT with Dice around `0.77-0.83`,
but the final ZeroTune output falls back to an old stable mask and gets Dice
`0.0`. This is a true recovery-policy problem: the gate detects a change, but
fallback is worse than the rejected SAM2 branch.

### 2. Empty-GT / target-disappearance frames

Representative cases: `testing/B_018`, `training/A_013`, `testing/A_018`.

Some frames have empty ground truth masks. The current causal pipeline keeps
outputting a non-empty last-stable or motion-warped mask, which causes huge
center-distance penalties. For example, `B_018` has 35 empty-GT frames and the
current output is non-empty in all of them.

This cannot be fixed by blindly outputting empty masks, because many Red frames
still contain a valid target. The recovery policy needs an explicit
target-presence signal or a conservative empty-target detector.

### 3. Small-target sensitivity

Representative case: `training/B_007`.

The target is very small. Dice is highly sensitive to tiny boundary shifts.
Naively promoting Yellow frames into stable history causes more later Red
decisions and reduces Dice from `0.8381` to `0.7561`.

## Recovery Experiments

### Aggressive empty fallback

Policy:

- If Red and SAM2 is tiny, output empty.
- If fallback is rejected, output empty.
- If lost mode is entered, output empty.

Result on top 8 failures:

- Mean Dice drops from `0.6439` to `0.4837`.
- Some cases improve (`B_018`, `A_013`), but many valid-target cases collapse
  (`A_018`, `X_005`, `C_002`, `A_026`).

Conclusion: reject. Empty fallback is too dangerous without a target-presence
classifier.

### Consecutive-Yellow stable update

Policy:

- After N consecutive Yellow SAM2 frames, allow SAM2 to update stable history.

Top-8 results:

| Policy | Mean Dice Delta | Notes |
| --- | ---: | --- |
| N=1 | -0.0486 | Too aggressive; badly hurts A_018 |
| N=2 | -0.0038 | Still slightly negative |
| N=3 | +0.0029 | Best top-8 setting, modest gain |

Full 88-case N=3 result:

| Metric | Baseline | N=3 Yellow Stable | Delta |
| --- | ---: | ---: | ---: |
| Mean Dice | 0.8785 | 0.8778 | -0.0007 |
| Mean Center Distance | 7.0167 px | 6.9958 px | -0.0209 px |
| Dice < 0.80 cases | 10 | 11 | +1 |

Conclusion: do not merge into main pipeline. It helps `A_026`, `C_017`, `B_006`,
and `B_026`, but harms `B_007` and several other small or ambiguous targets.

### Red SAM2 re-acquisition

Policy:

- Only intervene on Red frames.
- Re-accept the raw SAM2 mask before motion fallback only when it is still
  continuous with the previous accepted output:
  - `raw_prev_iou >= 0.65`
  - `raw_prev_center_jump <= 12 px`
  - previous-area ratio in `[0.50, 1.80]`
  - seed-area ratio in `[0.30, 3.00]`
  - largest-component ratio `>= 0.95`
- Do not let a Red raw SAM2 mask pollute rolling stable statistics unless the
  final gate also accepts it as non-Red.

Safety-set result on 12 cases (`top-8 failures + B_007/B_004/A_010/X_004`),
compared with the same re-gate control:

- Mean Dice delta: `+0.0073`
- Improved / worse / same: `7 / 1 / 4`
- `B_007` unchanged, so this avoids the small-target failure caused by
  Yellow-stable promotion.

Full 88-case cached-SAM2 result, compared with the previous full CUDA baseline:

| Metric | Baseline | Red re-acquire | Delta |
| --- | ---: | ---: | ---: |
| Mean Dice | 0.8785 | 0.8798 | +0.0013 |
| Mean Center Distance | 7.0167 px | 7.0127 px | -0.0040 px |
| Mean HD95 | 9.1525 px | 9.1006 px | -0.0519 px |
| Mean MASD | 6.6132 px | 6.5807 px | -0.0325 px |
| Dice < 0.80 cases | 10 | 9 | -1 |
| Dice < 0.85 cases | 21 | 20 | -1 |

Best improvements: `X_005`, `X_004`, `B_026`, `A_012`, `B_006`, `A_013`.
Worst drops: `C_002`, `C_023`, `A_018`, `A_028`, `C_017`.

Conclusion: merge as a controlled online hook, not as a complete recovery
solution. The gain is modest but broadly safe, and the mechanism is causal,
interpretable, and easy to disable for ablation.

### Thorax target-absence detector

Policy:

- Only active when `scanned_region == thorax`.
- If a Red frame has an empty cleaned SAM2 mask, output an empty mask instead
  of holding the last stable mask.
- If a thorax case stays in Red for a long run and raw SAM2 remains much smaller
  than the seed target, output empty only under conservative conditions:
  - `continuous_red_count + 1 >= 10`
  - `raw_sam2_area / seed_area <= 0.60`
- Keep this separate from abdomen/pelvis to avoid the `B_004` failure mode,
  where SAM2 becomes empty but the target is still present.

Data audit:

- Full 88 labeled cases contain 61 GT-empty frames, all in thorax.
- Thorax SAM2-empty false positives on GT-nonempty frames: `0`.
- Abdomen has one important counterexample: `B_004` has 38 SAM2-empty frames
  while GT is nonempty.

Full 88-case cached-SAM2 result, compared with the Red re-acquire baseline:

| Policy | Mean Dice | Delta | Dice < 0.80 | Changed Cases | Worse Cases |
| --- | ---: | ---: | ---: | ---: | ---: |
| Red re-acquire baseline | 0.8798 | - | 9 | - | - |
| Thorax SAM2-empty | 0.8826 | +0.0029 | 8 | 2 | 0 |
| Thorax SAM2-empty + long-Red tiny | 0.8830 | +0.0032 | 8 | 3 | 0 |

Changed cases:

| Case | Delta Dice | Delta Center Distance |
| --- | ---: | ---: |
| `training/A_013` | +0.1300 | -64.35 px |
| `testing/A_018` | +0.1229 | -59.47 px |
| `testing/B_018` | +0.0286 | -18.18 px |

Conclusion: merge as a controlled online target-absence detector. This is still
not a full recovery system, but it fixes a clinically important failure mode:
when the target leaves the visible cine-MRI frame, holding the last mask is much
worse than explicitly outputting empty.

### Thorax re-entry after target absence

Policy:

- Only active when `scanned_region == thorax`.
- Only considered after at least one explicit absence output:
  `thorax_sam2_empty` or `thorax_long_red_tiny`.
- Accept raw SAM2 as a re-entry candidate only when it is plausible relative to
  the seed target:
  - `raw_sam2_area / seed_area` in `[0.80, 1.30]`
  - center distance to seed center `<= 12 px`
  - largest-component ratio `>= 0.95`
- This is intentionally stricter than ordinary Red SAM2 re-acquisition because
  the previous frame may be empty and therefore previous-frame IoU is not useful.

Safety-set result:

- `A_018` improves by `+0.0045` Dice after the target reappears around frame 17.
- `B_018` no longer triggers false re-entry after raising the minimum seed-area
  ratio from `0.70` to `0.80`.
- `B_007`, `B_004`, `C_016`, `C_017`, and `A_013` are unchanged.

Full 88-case cached-SAM2 result, compared with the thorax target-absence
baseline:

| Metric | Absence Baseline | Re-entry | Delta |
| --- | ---: | ---: | ---: |
| Mean Dice | 0.8830 | 0.8830 | +0.0001 |
| Mean Center Distance | - | - | -0.0012 px |
| Dice < 0.80 cases | 8 | 8 | 0 |
| Improved / Worse / Same cases | - | `1 / 0 / 87` | - |

CUDA smoke on `testing/A_018` first 20 frames:

- Mean Dice improves to `0.8947`.
- Mean center distance improves to `0.7378 px`.
- Debug confirms `thorax_reentry_sam2` at frame 17.

Conclusion: merge as a very conservative online re-entry hook. It is not yet a
complete continuous recovery system, because frame 18 in `A_018` can still fall
back to `lost_mode_last_stable`. The next step is a short re-entry persistence
window, but that should be tested carefully to avoid reintroducing false
positives in `B_018`.

## Current Decision

The online main pipeline now includes controlled Red SAM2 re-acquisition, the
thorax target-absence detector, and the conservative thorax re-entry hook. The
rejected recovery policies remain out of the main route:

- Aggressive empty fallback is rejected.
- Consecutive-Yellow stable update is rejected.
- Red SAM2 re-acquisition is accepted as a conservative recovery hook.
- Thorax-only target-absence detection is accepted as a conservative empty-mask
  hook.
- Thorax re-entry after absence is accepted as a conservative single-frame
  recovery hook.

The next useful method step is still separate from this hook:

1. Add a short re-entry persistence window after `thorax_reentry_sam2`, visible
   in `A_018` around frame 18.
2. Use the offline line to produce high-confidence pseudo-labels and analyze
   whether CoTracker/backward SAM2 can identify recoverable failures.

## Remaining Failure Analysis After End-to-End Recovery

Evaluation directory: `outputs_labeled_eval_full_cuda_reentry`

Cases still below Dice `0.80`:

| Case | Split | Region | Dice | Center Distance | Main Pattern |
| --- | --- | --- | ---: | ---: | --- |
| `B_018` | testing | thorax | 0.4174 | 300.78 px | frequent target absence/reappearance, SAM2 also often hallucinates non-empty masks |
| `A_026` | training | abdomen | 0.4658 | 15.13 px | raw SAM2 is much better than gated output after frame 47 |
| `C_002` | testing | abdomen | 0.6869 | 5.52 px | raw SAM2 often better, but with area-growth instability |
| `C_016` | training | thorax | 0.7278 | 4.92 px | short severe lost-mode segment where raw SAM2 is good |
| `C_017` | testing | thorax | 0.7618 | 3.20 px | mixed Red recovery, raw SAM2 and ZeroTune similar overall |
| `X_001` | testing | abdomen | 0.7771 | 1.67 px | no Red frames; mostly boundary/shape accuracy limit |
| `A_021` | training | thorax | 0.7783 | 3.45 px | mostly Yellow; small persistent boundary/position error |
| `A_013` | training | thorax | 0.7801 | 6.39 px | mostly fixed by absence handling, residual errors before disappearance |

Auto-analysis summary:

- `A_026`, `C_002`, and `C_016` have many frames where raw SAM2 is better than
  the final gated output.
- `X_001` has no Red frames, so recovery logic is not the bottleneck; the issue
  is segmentation precision.
- `A_021` is mostly Yellow, suggesting conservative acceptance rather than hard
  failure.
- `B_018` remains qualitatively different: the target disappears frequently and
  raw SAM2 often hallucinates non-empty masks during empty-GT frames.

### Raw SAM2 persistence rescue experiment

Motivation:

- Ordinary Red re-acquisition compares raw SAM2 with the previous accepted mask.
- In cases like `A_026`, the previous accepted mask is stale, so this comparison
  fails even when raw SAM2 is temporally stable and much closer to GT.

Tested policy:

- Accept raw SAM2 during Red only when:
  - consecutive Red count `>= 6`
  - raw SAM2 IoU with previous raw SAM2 `>= 0.80`
  - raw SAM2 area / seed area in `[0.80, 1.40]`
  - largest-component ratio `>= 0.95`

Safety result on low-Dice plus sentinel cases:

- Strict policy improves `A_026` only.
- No sentinel case worsens under same-script comparison.

Full 88-case cached re-gate result versus same-script control:

| Metric | Control | Raw Persistence Strict | Delta |
| --- | ---: | ---: | ---: |
| Mean Dice | 0.883019 | 0.883113 | +0.000095 |
| Mean Center Distance | - | - | -0.0037 px |
| Improved / Worse / Same cases | - | `1 / 0 / 87` | - |

Changed case:

| Case | Dice Delta | Center Distance Delta |
| --- | ---: | ---: |
| `training/A_026` | +0.0083 | -0.33 px |

Conclusion: do not merge into the default online main pipeline yet. The signal
is real, but the net gain is too small for the added complexity. Keep this as an
experimental branch and revisit it only if we can generalize it beyond `A_026`,
for example by using offline CoTracker/backward-SAM2 agreement as a stronger
rescue confidence signal.

## Offline Forward/Backward Agreement Audit

Date: 2026-07-08

Purpose:

- Keep the online route strictly causal.
- Use offline backward SAM2 only as a research diagnostic and pseudo-label
  confidence source.
- Identify which remaining low-Dice cases still have recoverable signal in the
  generic SAM2 branches.

Outputs:

- `outputs_offline_backward_reentry/{split}/{case}/backward_sam2.mha`
- `outputs_offline_agreement_reentry/agreement_summary_by_case.csv`
- `outputs_offline_agreement_reentry/agreement_per_frame_all.csv`

### Low-Dice Case Summary

| Case | Split | ZeroTune Dice | Forward SAM2 Dice | Backward SAM2 Dice | Oracle Best Dice | Oracle Gain | High F/B Agreement |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `A_013` | training | 0.7801 | 0.7798 | 0.7270 | 0.7828 | +0.0027 | 0.1300 |
| `A_021` | training | 0.7783 | 0.7823 | 0.7552 | 0.7894 | +0.0111 | 0.3800 |
| `A_026` | training | 0.4658 | 0.6886 | 0.5881 | 0.7093 | +0.2435 | 0.1600 |
| `C_016` | training | 0.7278 | 0.8333 | 0.7670 | 0.8444 | +0.1166 | 0.1591 |
| `B_018` | testing | 0.4174 | 0.3770 | 0.3895 | 0.4310 | +0.0136 | 0.0286 |
| `C_002` | testing | 0.6869 | 0.7871 | 0.6310 | 0.8044 | +0.1175 | 0.0213 |
| `C_017` | testing | 0.7618 | 0.7620 | 0.7547 | 0.7966 | +0.0348 | 0.2553 |
| `X_001` | testing | 0.7771 | 0.7764 | 0.6291 | 0.7794 | +0.0022 | 0.0103 |

Aggregate over these 8 cases:

| Metric | Value |
| --- | ---: |
| Mean ZeroTune Dice | 0.6744 |
| Mean Forward SAM2 Dice | 0.7233 |
| Mean Backward SAM2 Dice | 0.6552 |
| Mean Oracle Best Dice | 0.7421 |
| Mean Oracle Gain over ZeroTune | +0.0677 |
| Mean high forward/backward agreement ratio | 0.1431 |

### Interpretation

The offline branch is useful, but not as a direct online replacement:

- `A_026`, `C_016`, and `C_002` are the main recoverable cases. Their forward
  SAM2 branch is substantially better than the current gated output, so the next
  online improvement should focus on accepting stable raw SAM2 recovery without
  reintroducing hallucinated masks.
- `B_018` remains a different failure mode. All branches are weak and 34 frames
  have Dice below 0.5 for ZeroTune, forward SAM2, and backward SAM2. This points
  to target absence/re-entry and ambiguity, not a simple gate problem.
- `X_001` has almost no oracle gain. The online control logic is not the
  bottleneck; this is mostly a small boundary/shape precision limit.
- `A_013`, `A_021`, and `C_017` have modest or small oracle space. They are not
  the best targets for more recovery rules unless a new rule is almost risk-free.

### Decision

Do not move backward SAM2 into the online pipeline. It is non-causal and its
average standalone Dice is below forward SAM2 on these hard cases.

Use this audit as an offline failure taxonomy:

1. Gate-recoverable raw-SAM2 cases: `A_026`, `C_016`, `C_002`.
2. Absence/re-entry ambiguity: `B_018`.
3. Boundary precision limit: `X_001`.
4. Mostly solved or low-upside cases: `A_013`, `A_021`, `C_017`.

The next implementation step should be a targeted online recovery policy for
class 1 only, using temporal raw-SAM2 persistence and strict anti-hallucination
constraints. CoTracker should remain offline until it proves that it separates
class 1 from class 2 better than forward/backward SAM2 agreement.

## Targeted Raw Relocation Rescue

Date: 2026-07-08

Motivation:

- `A_026` and `C_002` show recoverable raw SAM2 signal when the accepted mask has
  become stale.
- `B_018` and `B_004` show why a naive raw-SAM2 rescue is unsafe: raw masks can
  be stable but wrong, especially in disappearance or sudden-jump scenarios.

Tested policy:

- Only rescue Red frames when raw SAM2 is a partial relocation, not a completely
  disconnected jump:
  - raw-vs-previous IoU in `[0.05, 0.20]`
  - raw temporal IoU with previous raw SAM2 `>= 0.10`
  - raw area / seed area in `[0.80, 2.00]`
  - center jump from previous accepted mask `>= 18 px`
  - largest-component ratio `>= 0.95`
- Disable this rescue for thorax by default. Thorax remains controlled by the
  target-absence and re-entry rules.
- When this rescue fires, update the stable anchor because the old accepted mask
  is known to be stale.

Safety-set result:

| Case | Region | Control Dice | Relocation Dice | Delta |
| --- | --- | ---: | ---: | ---: |
| `A_026` | abdomen | 0.4933 | 0.6833 | +0.1901 |
| `C_002` | abdomen | 0.6734 | 0.6911 | +0.0177 |
| `B_004` | abdomen | 0.8248 | 0.8248 | 0.0000 |
| `B_018` | thorax | 0.4120 | 0.4120 | 0.0000 |

Full 88-case cached re-gate result versus same-script control:

| Metric | Control | Relocation Rescue | Delta |
| --- | ---: | ---: | ---: |
| Mean Dice | 0.882740 | 0.885101 | +0.002361 |
| Mean Center Distance | 5.3693 px | 5.3075 px | -0.0618 px |
| Improved / Worse / Same cases | - | `2 / 0 / 86` | - |
| Dice < 0.80 cases | 10 | 10 | 0 |

Changed cases:

| Case | Region | Dice Delta | Center Distance Delta |
| --- | --- | ---: | ---: |
| `A_026` | abdomen | +0.1901 | -5.10 px |
| `C_002` | abdomen | +0.0177 | -0.34 px |

Rejected extension:

- Forcing every `sam2_red_reacquire` to update the stable anchor improves
  `A_026` further, but introduces a small full-set regression in `C_022`
  (`-0.0052` Dice). This is rejected for the online default.

Decision:

- Merge raw relocation rescue into the online main route.
- Do not merge forced red-reacquire stable update.
- Keep the force-red-reacquire variant as an experiment only; it needs a better
  safety gate before it can be considered again.

## SENTRY-like Stable Update Admission

Date: 2026-07-08

Motivation:

- The rejected force-red-reacquire experiment showed the right direction but the
  wrong safety profile: it recovered `A_026` better, but regressed `C_022`.
- The useful idea from SENTRY-style tracking is to separate mask output from
  memory/stable-history write admission.

Policy:

- A `sam2_red_reacquire` mask may still be used as the current frame output.
- It may update the stable anchor only if it passes a separate admission gate:
  - non-thorax by default
  - raw area / seed area in `[1.00, 1.50]`
  - raw temporal IoU `>= 0.65`
  - largest-component ratio `>= 0.95`
- This rejects small unsafe re-acquire anchors such as `C_022`, while admitting
  the stale-anchor recovery event in `A_026`.

Full 88-case cached re-gate result versus same-script control:

| Metric | Control | Stable Admission | Delta |
| --- | ---: | ---: | ---: |
| Mean Dice | 0.885101 | 0.885149 | +0.000048 |
| Mean Center Distance | 5.3075 px | 5.3060 px | -0.0015 px |
| Improved / Worse / Same cases | - | `1 / 0 / 87` | - |
| Dice < 0.80 cases | 10 | 10 | 0 |

Changed case:

| Case | Region | Dice Delta | Center Distance Delta |
| --- | --- | ---: | ---: |
| `A_026` | abdomen | +0.0042 | -0.13 px |

Key smoke check using the current pipeline and cached SAM2 branches:

| Case | Region | Dice | Stable Admission |
| --- | --- | ---: | --- |
| `A_026` | abdomen | 0.6885 | admitted at frame 46 |
| `C_002` | abdomen | 0.7292 | admitted at frame 31 plus relocation at frame 26 |
| `C_022` | abdomen | 0.8750 | no admission |
| `B_004` | abdomen | 0.8229 | no admission |
| `B_018` | thorax | 0.4174 | no admission |

Decision:

- Merge stable update admission into the online pipeline as a conservative
  default.
- Keep it configurable via CLI/env flags.
- A final true end-to-end CUDA rerun is still recommended after this merge,
  because the current full result is a cached re-gate audit plus targeted smoke
  checks.
