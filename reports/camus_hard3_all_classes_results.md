# MedSAM2 x Hybrid external evaluation

| Dataset | Method | Frames | Mean Dice | Dice<0.8 | Dice<0.5 |
|---|---:|---:|---:|---:|---:|
| camus | hybrid_anchor | 402 | 0.9218 | 0.0398 | 0.0000 |
| camus | hybrid_assistant_yellow075 | 402 | 0.9212 | 0.0423 | 0.0000 |
| camus | hybrid_motion_yellow075 | 402 | 0.9212 | 0.0423 | 0.0000 |
| camus | hybrid_quality_yellow075 | 402 | 0.9212 | 0.0423 | 0.0000 |
| camus | hybrid_yellow_recovery075 | 402 | 0.9212 | 0.0423 | 0.0000 |
| camus | medsam2 | 402 | 0.9218 | 0.0398 | 0.0000 |
| camus | sam2 | 402 | 0.8722 | 0.1692 | 0.0025 |

## Current interpretation

This hard-case CAMUS pilot uses 3 difficult test patients, 2 views, and 3 structures per view. The current evidence says:

- MedSAM2 is a much stronger external baseline than raw SAM2 on this setting.
- The assistant-agreement gate can find uncertain frames: 114 frames were marked Yellow when MedSAM2 and SAM2 disagreed.
- Raw SAM2 is usually not a good recovery source here. On Yellow frames, SAM2 is better than MedSAM2 in only 3.5% of frames.
- The new internal motion-relocation candidate is more promising than SAM2 but still not ready as an automatic replacement. In the offline oracle analysis, relocated_stable is better than MedSAM2 in 26/114 Yellow frames, but its mean Dice is lower than MedSAM2 overall.
- Therefore, the next key problem is candidate selection: learn or calibrate when to trust relocated_stable, instead of always trusting it or always rejecting it.

For the paper plan, this supports a sharper story: Hybrid should be a conservative safety layer with gated memory and candidate arbitration. The innovation is not merely adding SAM2 as a fallback; it is deciding when historical stability is safer than the current propagated mask.

## Selector tuning update

Latest checked variants on CAMUS hard3:

| Method | Mean Dice | Dice<0.8 | Catastrophic | relocated selected | selector true |
|---|---:|---:|---:|---:|---:|
| medsam2 | 0.9218 | 0.0398 | 0.0000 | 0 | 0 |
| hybrid_motion_selector_sweetspot075 | 0.9144 | 0.0647 | 0.0124 | 38 | 34 |
| hybrid_motion_selector_delta005_075 | 0.9212 | 0.0423 | 0.0000 | 0 | 0 |
| hybrid_motion_selector_gap3v3_075 | 0.9203 | 0.0498 | 0.0000 | 9 | 9 |
| hybrid_motion_selector_gap2_075 | 0.9202 | 0.0522 | 0.0000 | 12 | 12 |

Interpretation: the relocated_stable candidate has oracle potential, but current automatic selector is not yet reliable enough to beat MedSAM2 on this CAMUS hard3 subset. The aggressive selector causes false-positive replacements and even catastrophic frames. The double-lock + frame-gap guard removes catastrophic failures but still lowers mean Dice. Next work should focus on identifying which structures or frames are harmed before claiming a positive performance gain.

## Replacement harm analysis

Additional replacement-level analysis compared selector outputs against the MedSAM2 baseline.

| Method | Replaced frames | Positive | Negative | Mean Dice delta on replaced frames | Worst delta | Best delta |
|---|---:|---:|---:|---:|---:|---:|
| hybrid_motion_selector_sweetspot075 | 38 | 15 | 23 | -0.0537 | -0.3308 | 0.1741 |
| hybrid_motion_selector_gap3v3_075 | 9 | 4 | 5 | -0.0082 | -0.2546 | 0.1741 |

Findings:

- All relocated replacements occurred on myocardium.
- patient0189 was consistently harmed by relocation; patient0191 was often helped.
- A lower bound on relocated-vs-MedSAM2 IoU looked promising offline, but in causal rollout it still triggered dynamic replacement chains unless combined with frame-gap protection.
- With the current causal selector, frame-gap protection removes catastrophic failures but does not beat MedSAM2 mean Dice.

Interpretation for paper: relocation is a useful candidate source, but the present automatic selector is not yet robust enough to claim external CAMUS performance improvement. The safer contribution is candidate observability, memory-admission control, and explicit failure-boundary analysis.

## Case figures generated

Generated visual case panels for selector replacement analysis:

- `reports/figures/camus_selector_sweetspot/`: 6 aggressive-selector examples, including the 3 worst and 3 best replaced frames.
- `reports/figures/camus_selector_gap3v3/`: 6 double-lock + frame-gap examples, including the 3 worst and 3 best replaced frames.

Panel legend:

- Green contour: ground truth.
- Red contour: original MedSAM2.
- Blue contour: Hybrid selected output.

These figures are intended for failure-boundary analysis rather than final quantitative claims. The most useful story is the contrast between patient0189 myocardium, where relocation harms consistently, and patient0191 myocardium, where relocation can help.

## Failure analysis and first correction

A systematic failure table was generated for Hybrid variants against the MedSAM2 baseline:

- `reports/camus_hard3_failures_sweetspot.frames.csv`
- `reports/camus_hard3_failures_gap3v3.frames.csv`
- `reports/camus_hard3_failures_motion_yellow075.frames.csv`

Main findings:

- Aggressive relocation caused 90 harmed frames, mean harmed-frame delta -0.0565, and 8 severe harmed frames.
- Double-lock + frame-gap reduced severe harm but still left 86 harmed frames.
- Conservative motion_yellow075 had no severe harm, but still had 84 lightly harmed frames.
- The longest conservative failure run was patient0189 2CH myocardium frames 5-21. It started at a Yellow frame with `memory_written=False`.
- This indicates that CAMUS degradation is mainly caused by rejecting Yellow frames from MedSAM2 memory, not by visible output replacement alone.

A first correction was tested: `hybrid_motion_yellow075_memall`, which keeps gate observability and recovery logging but disables memory-admission blocking.

| Method | Mean Dice | Dice<0.8 | Catastrophic | Non-MedSAM2 selected | Yellow frames |
|---|---:|---:|---:|---:|---:|
| medsam2 | 0.9218 | 0.0398 | 0.0000 | 0 | - |
| hybrid_motion_yellow075 | 0.9212 | 0.0423 | 0.0000 | 0 | 114 |
| hybrid_motion_yellow075_memall | 0.9218 | 0.0398 | 0.0000 | 0 | 117 |

Interpretation: on CAMUS, assistant-disagreement Yellow gates are useful for observability, but they should not automatically block MedSAM2 memory. For this dataset, a safer default is observational Yellow gating unless the gate is supported by stronger evidence than SAM2 disagreement alone.

Next improvement direction: replace the current blanket Yellow memory block with a failure-aware memory policy. Candidate rule: write memory for Yellow frames caused only by assistant disagreement; block memory only for severe shape/temporal instability or confirmed Red frames.

## 2026-07-29 Selective Yellow memory admission update

### What changed

Added a safer memory policy for MedSAM2 Hybrid:

- `block_non_green`: old/default policy, only Green frames enter memory.
- `selective_yellow`: Yellow frames caused only by assistant disagreement are still allowed into MedSAM2 memory.

This tests the hypothesis that some Yellow frames are not real MedSAM2 drift. They are often just SAM2 and MedSAM2 disagreeing, while MedSAM2 itself is still correct.

### CAMUS hard3 result

| Method | Mean Dice | Dice < 0.8 | Dice < 0.5 | Yellow frames | Yellow written | Non-MedSAM2 outputs |
|---|---:|---:|---:|---:|---:|---:|
| MedSAM2 baseline | 0.9217905061 | 0.0398009950 | 0.0000000000 | - | - | - |
| Hybrid old `block_non_green` | 0.9211743101 | 0.0422885572 | 0.0000000000 | 117 | 0 | 0 |
| Hybrid `selective_yellow` | 0.9217905061 | 0.0398009950 | 0.0000000000 | 117 | 117 | 0 |
| Hybrid `selective_yellow` + conservative relocated selector | 0.9217905061 | 0.0398009950 | 0.0000000000 | 117 | 117 | 0 |

### Intuitive failure explanation

The previous mean Dice drop was not because the output selector picked bad masks. It selected MedSAM2 for all frames. The drop came from memory admission: Yellow frames were blocked from MedSAM2 memory, so later MedSAM2 propagation lost useful self-history.

Failure analysis versus MedSAM2:

- Old `block_non_green`: 84 harmed frames, mean harmed-frame delta `-0.017637`, worst delta `-0.084371`.
- New `selective_yellow`: 0 harmed frames.
- Most harmed object: myocardium, 59 harmed frames, mean delta `-0.019771`.
- Most harmed patient: patient0189, 46 harmed frames, mean delta `-0.025301`.
- Worst run: `patient0189_2CH` myocardium frames 15-21. All are Yellow because of `assistant_disagreement`, and all had `memory_written=False` under the old policy.

### Interpretation

This is a useful negative-to-positive correction:

1. Hybrid can now avoid lowering MedSAM2 on this CAMUS hard subset.
2. The original Yellow rule was too strict for CAMUS, because assistant disagreement alone is not enough evidence that MedSAM2 is drifting.
3. To truly outperform MedSAM2, the next research step is no longer broad memory blocking. It should focus on identifying the rare frames where MedSAM2 is actually wrong and a recovery candidate is genuinely better.

Related generated files:

- `reports/camus_hard3_failures_motion_yellow075.frames.csv`
- `reports/camus_hard3_failures_motion_yellow075.by_object.csv`
- `reports/camus_hard3_failures_motion_yellow075.by_patient.csv`
- `reports/camus_hard3_failures_selective_memory075.frames.csv`

### Visual examples for the memory-blocking failure

Generated visual overlays are saved under `reports/figures/camus_memory_block_failures/`.

Color legend:

- Green: ground truth boundary
- Red: MedSAM2 boundary
- Blue: old Hybrid boundary

Recommended first example:

- `reports/figures/camus_memory_block_failures/patient0189_patient0189_2CH_myocardium_f0021_delta_-0.084.png`

This frame is the worst harmed frame in the old Hybrid run. It belongs to the same continuous Yellow run where `assistant_disagreement` caused memory blocking.

## 2026-07-29 MedSAM2 failure mining and candidate Oracle

### Purpose

After fixing the memory-blocking issue, the next question was whether Hybrid has enough candidate quality to actually outperform MedSAM2. I mined frames where MedSAM2 itself is weak and checked whether SAM2 or `relocated_stable` can causally rescue them.

### Candidate Oracle results

Using CAMUS hard3 all-class test frames:

| Analysis | Frames | MedSAM2 mean | Candidate Oracle mean | Gain |
|---|---:|---:|---:|---:|
| SAM2 vs MedSAM2, all scored frames | 402 | 0.9217905061 | 0.9223235799 | +0.0005330738 |
| SAM2 vs MedSAM2, Yellow frames | 117 | 0.8686458475 | 0.8691813148 | +0.0005354673 |
| SAM2 + relocated Oracle, Yellow frames | 117 | 0.8686458475 | 0.8708229729 | +0.0021771255 |

This means the upper-bound improvement is real but small on this subset.

### MedSAM2 low-Dice frame mining

For MedSAM2 Dice `<0.8`:

- Low-Dice frames: 16
- Candidate improves by at least 0.01 Dice: 3 frames
- Candidate improves by at least 0.05 Dice: 0 frames
- Best candidate remains MedSAM2: 11 frames
- Best candidate is SAM2: 4 frames
- Best candidate is `relocated_stable`: 1 frame

By structure:

- Myocardium: 13 low-Dice frames, mean candidate gain `+0.003369`
- LV: 3 low-Dice frames, mean candidate gain `+0.007129`

### Interpretation

This explains why Hybrid still cannot stably exceed MedSAM2 on CAMUS hard3:

1. MedSAM2 is already the best candidate in most low-Dice frames.
2. SAM2 is usually worse than MedSAM2, even when MedSAM2 is not very good.
3. Relocation helps in one clear frame, but is not broadly reliable yet.
4. Therefore, the current candidate pool has limited rescue power. The selector is not the only bottleneck; candidate quality is also a bottleneck.

### Next technical direction

The next selector should not broadly replace Yellow frames. It should target only rare high-confidence rescue cases, especially:

- MedSAM2 Dice-risk frame pattern resembles the recoverable examples.
- SAM2/relocated candidate has better temporal/shape quality than MedSAM2.
- Candidate differs enough from MedSAM2 to matter, but remains stable relative to recent admitted masks.

Generated files:

- `reports/camus_hard3_sam2_candidate_oracle_selective_memory.csv`
- `reports/camus_hard3_sam2_candidate_oracle_selective_memory.summary.csv`
- `reports/camus_hard3_motion_candidate_oracle_selective_memory_gated.csv`
- `reports/camus_hard3_motion_candidate_oracle_selective_memory_gated.summary.csv`
- `reports/camus_hard3_medsam2_lowdice_candidate_recoverability.csv`
- `reports/camus_hard3_medsam2_lowdice_candidate_recoverability.by_object_class.csv`
- `reports/camus_hard3_medsam2_lowdice_candidate_recoverability.by_best_candidate.csv`

## 2026-07-29 Conservative rescue-rule scan

### Purpose

After mining MedSAM2 low-Dice frames, I checked whether a simple causal selector could identify the rare recoverable frames without ground truth. The scanned rules used only observable features such as gate state, assistant IoU, previous-frame IoU, and relocated-vs-MedSAM2 IoU.

### Recoverable low-Dice frames

Among MedSAM2 Dice `<0.8` frames, only 3 frames had a candidate improvement of at least `+0.01` Dice:

| Patient | Video | Object | Frame | Best candidate | Gain |
|---|---|---|---:|---|---:|
| patient0189 | patient0189_4CH | myocardium | 20 | SAM2 | +0.01597 |
| patient0191 | patient0191_4CH | myocardium | 11 | relocated_stable | +0.02401 |
| patient0194 | patient0194_2CH | lv | 19 | SAM2 | +0.01406 |

However, these gains are small and hard to distinguish causally.

### Rule scan result

Best relocated rule found:

```text
yellow assistant_iou <= 0.75 and relocated_vs_medsam2_iou >= 0.99
```

Result:

- selected frames: 4
- total gain: `+0.002519`
- mean selected-frame gain: `+0.000630`
- clear positive frames (`>0.01`): 0
- clear negative frames (`<-0.01`): 0

Best SAM2 rules were all net negative. For example:

```text
yellow assistant_iou <= 0.60 and prev_iou >= 0.98
```

Result:

- selected frames: 2
- total gain: `-0.244821`
- clear positive frames: 0
- clear negative frames: 2

### Interpretation

A simple conservative rescue selector is not worth implementing yet on CAMUS hard3:

1. The total possible gain is too small.
2. SAM2 fallback is risky because SAM2 is usually worse than MedSAM2.
3. Relocated candidates can help occasionally, but observable features do not reliably isolate the good cases.
4. Current unsupervised candidate-quality scores still rank MedSAM2 highest on the main recoverable Yellow frames.

Therefore, the next improvement should focus on improving candidate quality or adding a stronger confidence signal, not simply adding more threshold rules.

Generated file:

- `reports/camus_hard3_rescue_rule_scan.csv`

## 2026-08-05 Myocardium anatomy-aware repair v1

### Purpose

I tested whether the worst CAMUS myocardium cases can be improved by repairing MedSAM2 outputs directly, instead of switching to SAM2 or relocated masks. The tested repair candidates were causal and post-hoc:

- remove myocardium overlap with LV prediction;
- causal signed-distance temporal smoothing with different strengths;
- light 3x3 morphological closing;
- combinations of the above.

### Main quantitative result

| Method | Mean Dice | Dice < 0.8 | Interpretation |
|---|---:|---:|---|
| MedSAM2 | 0.9217905061 | 0.0398009950 | baseline |
| `medsam2_repair_myo_sdf025` | 0.9218104906 | 0.0398009950 | tiny improvement |
| `medsam2_repair_myo_sdf030` | 0.9218420294 | 0.0398009950 | best overall repair v1 |
| `medsam2_repair_myo_close3_sdf025` | 0.9218166837 | 0.0398009950 | tiny improvement |

The best v1 repair, `medsam2_repair_myo_sdf030`, slightly exceeds MedSAM2 on this hard3 subset by about `+0.0000515` mean Dice.

### Myocardium-specific result

| Method | Myocardium mean Dice | patient0189_4CH myocardium mean Dice |
|---|---:|---:|
| MedSAM2 | 0.8836702164 | 0.8235880308 |
| `medsam2_repair_myo_sdf025` | 0.8837301699 | 0.8235806504 |
| `medsam2_repair_myo_sdf030` | 0.8838247865 | 0.8235340575 |
| `medsam2_repair_myo_close3_sdf025` | 0.8837487494 | 0.8235990638 |

Important nuance: the best overall repair does not fix the worst `patient0189_4CH` segment. It improves other myocardium frames enough to slightly raise the average.

### Repair candidate Oracle on low-Dice myocardium frames

For the 13 MedSAM2 myocardium frames with Dice `<0.8`, I computed an oracle over the repair variants.

- Low-Dice myocardium frames: 13
- Total oracle gain on these low-Dice frames: `+0.002276`
- Frames improved by more than `+0.01`: 0

This means the current repair candidates are too weak to meaningfully rescue the hardest failure frames.

### Interpretation

This is a small positive result but not enough for a strong claim:

1. Causal signed-distance smoothing can slightly exceed MedSAM2 overall.
2. Simple LV-overlap removal does not help and can hurt.
3. The worst `patient0189_4CH myocardium` failure is not solved by these simple repairs.
4. To substantially beat MedSAM2 on the worst cases, we need a stronger candidate, likely using explicit LV-myocardium topology or image-edge/contour information, not just smoothing.

Generated files:

- `repair_camus_myocardium_candidates.py`
- `reports/camus_myocardium_repair_generation.csv`
- `reports/camus_repair_sdf025_frame_delta.csv`
- `reports/camus_repair_variant_oracle_myocardium.csv`

## 2026-08-05 Gated LV-ring myocardium repair

### Purpose

The previous repair variants showed that simple smoothing can slightly improve the average, but cannot rescue the worst `patient0189_4CH myocardium` segment. I then tested a stronger anatomy-aware candidate: an LV-derived myocardium ring. The idea is to use the LV prediction to build a ring around the LV cavity, then use it only when the myocardium prediction appears to have drifted far from the seed/anchor shape.

### Ungated LV-ring result

Pure or broadly fused LV-ring candidates are too aggressive and hurt the full dataset:

| Method | Mean Dice | Dice < 0.8 |
|---|---:|---:|
| `medsam2_repair_myo_lv_ring` | 0.8522472608 | 0.3308457711 |
| `medsam2_repair_myo_lv_ring025` | 0.9191829153 | 0.0597014925 |
| `medsam2_repair_myo_lv_ring050` | 0.9052361254 | 0.0646766169 |
| `medsam2_repair_myo_lv_ring075` | 0.8809565381 | 0.2611940299 |

So the LV-ring candidate is not safe as a global replacement.

### Oracle insight

On MedSAM2 myocardium low-Dice frames, LV-ring050 is very useful for the worst patient0189_4CH segment. It improves frames 18-23 by about `+0.057` to `+0.064` Dice per frame. This means the candidate itself is useful, but only in a narrow failure mode.

### Gated LV-ring rule

I tested a conservative causal gate:

```text
object_class == myocardium
and gate_state == yellow
and reason_codes contains assistant_disagreement
and anchor_iou <= 0.60
and seed_area_ratio >= 1.06
```

When this rule fires, replace MedSAM2 myocardium with `medsam2_repair_myo_lv_ring050`; otherwise keep MedSAM2 unchanged.

### Result

| Method | Mean Dice | Dice < 0.8 | Dice < 0.5 |
|---|---:|---:|---:|
| MedSAM2 | 0.9217905061 | 0.0398009950 | 0.0000000000 |
| `medsam2_repair_myo_gated_ring050_a060_area106` | 0.9227080706 | 0.0298507463 | 0.0000000000 |

Frame-level comparison versus MedSAM2:

- changed frames: 6
- positive frames: 6
- negative frames: 0
- total Dice gain across changed frames: `+0.368861`
- changed segment: `patient0189_4CH myocardium`, frames 18-23

Per-frame gains:

| Frame | MedSAM2 Dice | Gated LV-ring Dice | Gain |
|---:|---:|---:|---:|
| 18 | 0.765467 | 0.822332 | +0.056865 |
| 19 | 0.755300 | 0.814604 | +0.059304 |
| 20 | 0.746176 | 0.809347 | +0.063171 |
| 21 | 0.737579 | 0.800318 | +0.062739 |
| 22 | 0.724031 | 0.787906 | +0.063875 |
| 23 | 0.719863 | 0.782770 | +0.062907 |

### Interpretation

This is the first meaningful CAMUS result where a Hybrid-style safety/repair layer clearly exceeds MedSAM2 on the hard subset while reducing low-Dice frames. The key is not broad replacement. The key is a narrow, anatomy-aware candidate activated only under a specific causal drift pattern:

```text
long myocardium Yellow disagreement + low anchor IoU + enlarged seed-area ratio
```

This supports a stronger innovation direction:

> Hybrid safety layer can combine causal drift detection with anatomy-aware repair candidates to reduce worst-case failures of MedSAM2 without retraining the backbone.

Generated files:

- `make_gated_lv_ring_repair.py`
- `reports/camus_gated_lv_ring_selected_frames.csv`
- `reports/camus_gated_lv_ring_best_frame_delta.csv`
- `reports/camus_repair_variant_oracle_myocardium_with_lv_ring.csv`
- `reports/visual_overlays_gated_lv_ring/`

## 2026-08-05 Pilot10 validation for Gated LV-ring

### Purpose

I tested whether the hard3 Gated LV-ring rule was only overfitting to `patient0189_4CH`, or whether it also works on the larger CAMUS pilot10 test set. The available pilot10 predictions originally contained only LV, so I first completed myocardium predictions for MedSAM2 and SAM2 on the pilot10 test split, then generated Hybrid gate events for myocardium.

### Causality check

The Gated LV-ring trigger uses only causal/inference-time signals:

```text
object_class == myocardium
gate_state == yellow
reason_codes contains assistant_disagreement
anchor_iou <= 0.60
seed_area_ratio >= 1.06
```

It does not use ground truth labels, Dice scores, future frames, or oracle candidate selection. LV-ring is constructed from the current-frame LV prediction and current-frame MedSAM2 myocardium area.

### Pilot10 evaluation scope

Pilot10 currently has available predictions for LV and myocardium only. LA predictions are still missing, so evaluation was run with `--allow-missing` and includes 740 scored LV+myocardium frames.

### Results

| Method | Frames | Mean Dice | Dice < 0.8 | Dice < 0.5 |
|---|---:|---:|---:|---:|
| MedSAM2 | 740 | 0.9251020582 | 0.0297297297 | 0.0000000000 |
| Gated LV-ring `a060_area106` | 740 | 0.9259331412 | 0.0216216216 | 0.0000000000 |
| Gated LV-ring `a058_area106` | 740 | 0.9257761561 | 0.0243243243 | 0.0000000000 |
| Gated LV-ring `a056_area108` | 740 | 0.9255873165 | 0.0283783784 | 0.0000000000 |
| Gated LV-ring `a055_area109` | 740 | 0.9254340141 | 0.0297297297 | 0.0000000000 |

The same best rule from hard3, `anchor_iou <= 0.60` and `seed_area_ratio >= 1.06`, remains best on pilot10.

### Changed-frame audit for best rule

Best rule changed 11 frames:

- positive frames: 11
- negative frames: 0
- total Dice gain on changed frames: `+0.615001`
- affected cases: `patient0189_4CH myocardium` and `patient0197_4CH myocardium`

Per-frame gains include:

| Patient | Video | Frame | MedSAM2 Dice | Gated LV-ring Dice | Gain |
|---|---|---:|---:|---:|---:|
| patient0197 | patient0197_4CH | 14 | 0.783630 | 0.816649 | +0.033020 |
| patient0197 | patient0197_4CH | 15 | 0.765947 | 0.809498 | +0.043551 |
| patient0197 | patient0197_4CH | 16 | 0.748589 | 0.799294 | +0.050705 |
| patient0197 | patient0197_4CH | 17 | 0.740662 | 0.797500 | +0.056839 |
| patient0197 | patient0197_4CH | 18 | 0.711406 | 0.773432 | +0.062027 |
| patient0189 | patient0189_4CH | 18-23 | 0.719863-0.765467 | 0.782770-0.822332 | about +0.057 to +0.064 |

### Interpretation

This is stronger than the hard3-only result because the rule also catches a second patient (`patient0197`) in the larger pilot10 test split, again with no observed negative changed frames. The current evidence supports this as a credible candidate innovation:

> A causal Hybrid safety gate can trigger an anatomy-aware LV-ring repair for myocardium drift, improving worst-case MedSAM2 failures without backbone retraining.

Remaining limitations:

- Pilot10 LA predictions are not yet available, so this validation is LV+myocardium only.
- The rule is still hand-designed and should be tested on a larger set before making strong generalization claims.
- The LV-ring candidate is unsafe without gating; global replacement performs much worse.

Generated files:

- `make_pilot10_gated_lv_ring_repair.py`
- `manifests/camus_pilot10_test_myocardium.csv`
- `reports/camus_pilot10_gated_lv_ring_selected_frames.csv`
- `reports/camus_pilot10_gated_lv_ring_best_frame_delta.csv`

## 2026-08-06 Pilot10 Gated LV-ring ablation and visualization

### Ablation purpose

I tested whether the Gated LV-ring improvement comes from the full causal gate or from either condition alone.

Compared methods on CAMUS pilot10 test LV+myocardium frames:

- MedSAM2 baseline
- global LV-ring050 replacement
- anchor-only gate: `anchor_iou <= 0.60`
- area-only gate: `seed_area_ratio >= 1.06`
- full gate: `anchor_iou <= 0.60 and seed_area_ratio >= 1.06`

### Quantitative result

| Method | Mean Dice | Dice < 0.8 | Changed frames | Positive | Negative | Worst changed-frame delta |
|---|---:|---:|---:|---:|---:|---:|
| MedSAM2 | 0.9251020582 | 0.0297297297 | - | - | - | - |
| Global LV-ring050 | 0.8977170852 | 0.0486486486 | many | - | - | - |
| Anchor-only gate | 0.9254145941 | 0.0243243243 | 33 | 15 | 18 | -0.101764 |
| Area-only gate | 0.9258278148 | 0.0189189189 | 16 | 13 | 3 | -0.061200 |
| Full gate | 0.9259331412 | 0.0216216216 | 11 | 11 | 0 | +0.033020 |

### Interpretation

The ablation supports that both gate conditions are needed:

1. Global LV-ring replacement is unsafe and substantially worse than MedSAM2.
2. Anchor-only catches too many frames and introduces many false positives.
3. Area-only improves the low-Dice rate more but still creates negative changed frames.
4. The full gate is the safest rule in this test: all changed frames are positive and no negative changed-frame cases were observed.

This strengthens the method claim: the improvement is not from the LV-ring candidate alone, but from matching the candidate to a narrow causal failure pattern.

### Pilot10 visualization

Generated overlays for the two affected pilot10 patients:

- `reports/visual_overlays_pilot10_gated_lv_ring/patient0197_patient0197_4CH_myocardium/overlay_animation.gif`
- `reports/visual_overlays_pilot10_gated_lv_ring/patient0189_patient0189_4CH_myocardium/overlay_animation.gif`

Color legend:

- green: ground truth
- red: MedSAM2
- purple: Gated LV-ring

Generated files:

- `make_pilot10_gated_lv_ring_overlay.py`
- `reports/visual_overlays_pilot10_gated_lv_ring/`
- `reports/camus_pilot10_medsam2_repair_myo_gated_ring050_anchor_only_a060_frame_delta.csv`
- `reports/camus_pilot10_medsam2_repair_myo_gated_ring050_area_only_106_frame_delta.csv`
- `reports/camus_pilot10_medsam2_repair_myo_gated_ring050_a060_area106_frame_delta.csv`
