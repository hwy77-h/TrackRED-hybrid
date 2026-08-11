# Reliability-Gated Online Target Tracking for MRI-Guided Radiotherapy

## Authors

TBD

## Affiliations

TBD

## Synopsis

Online target tracking is important for MRI-guided radiotherapy, but strong segmentation trackers may still produce drift, mask collapse, or hallucination. We propose a conservative reliability-gated tracking framework built around a fine-tuned SAM2/MedSAM2-style tracker. The framework uses causal temporal and shape cues to monitor mask reliability, regulate memory updates, and restrict correction to high-confidence catastrophic failures. In a local TrackRAD labeled evaluation, the reliability-gated hybrid preserved the raw tracker output for most frames while reducing low-Dice cases and improving center and surface distance metrics. These results support reliability-aware tracking as an interpretable online safety layer for MR-guided treatment workflows.

## Introduction

MRI-guided radiotherapy and MR-linac systems enable repeated imaging during treatment, creating an opportunity for online target tracking and motion-aware guidance [4,5]. Foundation-model-based segmentation trackers can propagate a first-frame target annotation through MR image sequences with strong average accuracy [1-3]. However, online treatment workflows also require reliability: an algorithm should detect unstable masks, avoid propagating corrupted memory, and handle rare failures such as target hallucination or mask collapse.

We propose a conservative reliability-gated framework for online MR-linac target segmentation. Rather than replacing the fine-tuned tracker backbone, the method adds a causal reliability layer that controls memory admission and limits output correction to high-confidence failures.

## Materials and Methods

The framework receives a 2D MR-linac image sequence and a binary target mask on the first frame. A fine-tuned SAM2/MedSAM2-style tracker generates the primary mask sequence, while ZeroTune is used only as a same-frame backup candidate for fallback and absence handling. For each subsequent frame, the reliability monitor evaluates current and historical mask consistency using only causal information, including area consistency, previous-frame overlap, center displacement, component structure, seed-area consistency, and consecutive warning state. Thresholds were set on labeled development and failure-analysis cases using non-parametric quantiles plus conservative safety margins, then held fixed for causal test-time inference.

Frames are assigned to reliability states (Figure 1). Reliable frames are emitted and written to stable history. Uncertain frames are emitted with selective memory admission. High-risk frames are not automatically replaced; correction or absence handling is triggered only when multiple cues indicate catastrophic failure. This non-invasive default is designed to reduce false-positive fallback intervention while maintaining online operation.

Performance was evaluated on the labeled TrackRAD dataset [4,5] using Dice similarity coefficient, center distance, Hausdorff distance 95% (HD95), mean average surface distance (MASD), low-Dice case count, and intervention ratios. CAMUS analyses are retained only as internal supporting material for memory-admission behavior and are not included as a primary abstract claim.

## Results

On the local TrackRAD 88-case evaluation, the reliability-gated hybrid improved mean Dice from 0.8997 to 0.9035 compared with the raw fine-tuned tracker and reduced Dice < 0.80 cases from 6 to 3 (Table 1). Center distance improved from 6.5653 to 5.1758 mm, HD95 from 8.1407 to 6.7514 mm, and MASD from 6.2123 to 4.8045 mm. The accepted raw-tracker ratio was 0.9486, while correction/fallback was limited to 0.0383 of frames, supporting the conservative intervention design. Existing local timing logs indicate 0.0327 s/frame for the reliability-gated hybrid; final throughput will be remeasured under identical hardware before submission.

Qualitative examples (Figure 2) illustrate two roles of the reliability gate: suppressing target hallucination during thorax absence and exposing a boundary case where aggressive fallback can degrade an otherwise accurate raw tracker. These examples motivate conservative correction: reliability states should inform observability and memory admission, but disagreement alone should not force output replacement.

## Discussion

The results suggest that reliability gating can provide an interpretable safety layer around strong foundation-model trackers. The key design choice is conservative intervention: most abnormal frames should be observed or handled through memory admission rather than immediately replaced. This is relevant for MR-guided radiotherapy, where false-positive correction may be harmful and online methods cannot use future frames.

The current method is rule-based and should be interpreted as a reliability framework rather than a fully learned failure detector. Future work should calibrate reliability scores across anatomy and scanners, improve recovery candidate quality, and evaluate latency and robustness in treatment-like workflows.

## Conclusion

A conservative reliability gate can augment SAM2/MedSAM2-style MR-linac target tracking by regulating memory updates and limiting correction to high-confidence failures. This provides an interpretable causal safety layer for online MRI-guided radiotherapy tracking.

## Table 1. Local TrackRAD labeled evaluation

| Method | N | Dice | CD (mm) | HD95 (mm) | MASD (mm) | Low-Dice cases | Raw | Corr./fallback |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Raw fine-tuned tracker | 88 | 0.8997 | 6.5653 | 8.1407 | 6.2123 | 6 | - | - |
| ZeroTune current | 88 | 0.8842 | 5.3733 | 7.4613 | 4.9534 | 8 | - | - |
| Reliability-gated hybrid | 88 | 0.9035 | 5.1758 | 6.7514 | 4.8045 | 3 | 0.9486 | 0.0383 |

## Figure Captions

**Figure 1.** Reliability-gated online MR-linac target tracking framework. A fine-tuned SAM2/MedSAM2-style tracker generates the primary mask from the MR-linac image sequence and first-frame target mask. A causal reliability monitor evaluates current and historical mask consistency, routes reliable frames to memory update, treats uncertain frames with selective memory admission, and restricts correction or absence handling to high-confidence catastrophic failures.

**Figure 2.** Representative MR-linac tracking cases. Temporal windows compare raw tracker and reliability-gated outputs at t-2, t, and t+2 around selected failure frames. Ground truth contours are overlaid in green, raw tracker contours in red, and gated contours in blue; red dashed boxes mark hallucinated or degraded mask regions, highlighting how the failure evolves online.

## Acknowledgements

TBD. Include TrackRAD challenge/data acknowledgements and funding or lab support if applicable.

## References

1. Kirillov A, Mintun E, Ravi N, et al. Segment Anything. arXiv:2304.02643, 2023.

2. Ravi N, Gabeur V, Hu YT, et al. SAM 2: Segment Anything in Images and Videos. arXiv:2408.00714, 2024.

3. Ma J, He Y, Li F, Han L, You C, Wang B. Segment anything in medical images. Nature Communications. 2024;15:654.

4. Wang Y, Fan Y, Zhao Y, et al. TrackRAD2025 challenge dataset: real-time tumor tracking for MRI-guided radiotherapy. Medical Physics. 2025.

5. Blocker TJ, Gorts PAW, Wang Y, et al. MRIgRT real-time target tracking: TrackRAD2025 challenge report. Medical Image Analysis. 2026;112:104134.
