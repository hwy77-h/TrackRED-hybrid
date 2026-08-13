# ReGate-Track: Reliability-Gated Online Target Tracking for MRI-Guided Radiotherapy

## Authors

TBD

## Affiliations

TBD

## Synopsis

Online target tracking is important for MRI-Guided Radiotherapy and MR-linac systems, but strong segmentation trackers may still produce drift, mask collapse, or target hallucination. We propose **ReGate-Track**, a **Re-liability-Gated Online Tracking Framework** built around a fine-tuned SAM2/MedSAM2 **Base-Tracker**. ReGate-Track integrates a **Causal Reliability Monitor (CRM)**, **Stable Memory Admission (SMA/MemGate)**, a **Catastrophic Failure Gate (CFG)**, and a ZeroTune-based **Zero-Fallback** module to regulate memory updates and restrict output correction to high-confidence failures. In a local TrackRAD labeled evaluation, ReGate-Track preserved the raw Base-Tracker output for most frames while reducing low-Dice cases and improving center and surface distance metrics. These results support reliability-aware tracking as an interpretable online safety layer for MR-guided treatment workflows.

## Introduction

MRI-Guided Radiotherapy and MR-linac systems enable repeated imaging during treatment, creating an opportunity for online target tracking and motion-aware guidance [4,5]. Foundation-model-based segmentation trackers can propagate a first-frame target annotation through MR image sequences with strong average accuracy [1-3]. However, online treatment workflows also require reliability: an algorithm should detect unstable masks, avoid propagating corrupted memory, and handle rare failures such as target hallucination or mask collapse.

We propose **ReGate-Track**, a **Re-liability-Gated Online Tracking Framework** for online MR-linac target segmentation. Rather than replacing the fine-tuned tracker backbone, ReGate-Track adds an interpretable causal reliability layer composed of five modules: a fine-tuned SAM2/MedSAM2 **Base-Tracker**, a **Causal Reliability Monitor (CRM)**, **Stable Memory Admission (SMA/MemGate)**, a **Catastrophic Failure Gate (CFG)**, and a ZeroTune-based **Zero-Fallback** module.

## Materials and Methods

ReGate-Track receives a 2D/3D MR-linac image sequence and a binary first-frame target mask instance. The **Base-Tracker**, implemented as a fine-tuned SAM2/MedSAM2-style tracker, extracts frame-level features and propagates the initial target instance through the sequence to generate a raw mask candidate for each frame. As shown in the architecture diagram in Figure 1, the dataflow proceeds from MR image/instance slices and feature maps to raw mask candidates, followed by CRM-based reliability scoring, SMA memory admission, CFG failure interception, and final online mask output.

For each subsequent frame, the **CRM** evaluates current and historical mask consistency using only causal information, including area consistency, previous-frame IoU overlap, center displacement, motion vectors, component structure, seed-area consistency, and consecutive warning state. Thresholds were set on labeled development and failure-analysis cases using non-parametric quantiles plus conservative safety margins, then held fixed for causal test-time inference.

The CRM assigns each frame to a Green, Yellow, or Red reliability state. Green frames are emitted and admitted into the **SMA/MemGate** stable memory bank. Yellow frames are emitted as raw masks but receive selective or frozen memory updates. Red frames are treated as high risk, but are not automatically replaced. The **CFG** permits correction only when multiple causal cues indicate catastrophic failure. When CFG approves intervention, **Zero-Fallback**, based on ZeroTune, provides a same-frame backup candidate for fallback or target-absence handling.

This non-invasive default is designed to reduce false-positive fallback intervention while maintaining online operation. ReGate-Track remains causal: it uses only the current frame, the first-frame target instance, and previously admitted history, without access to future frames.

Performance was evaluated on the labeled TrackRAD dataset [4,5] using Dice similarity coefficient, center distance (CD, mm), Hausdorff distance 95% (HD95, mm), mean average surface distance (MASD, mm), low-Dice case count, raw acceptance ratio, and correction/fallback ratio. CAMUS analyses were retained only as internal supporting material for memory-admission behavior and are not included as a primary abstract claim.

## Results

On the local TrackRAD 88-case evaluation, ReGate-Track improved mean Dice from 0.8997 to 0.9035 compared with the raw Base-Tracker and reduced Dice < 0.80 cases from 6 to 3 (Table 1). CD improved from 6.5653 to 5.1758 mm, HD95 from 8.1407 to 6.7514 mm, and MASD from 6.2123 to 4.8045 mm. The accepted raw Base-Tracker ratio was 0.9486, while CFG-approved correction/fallback was limited to 0.0383 of frames, supporting the conservative intervention design. Existing local timing logs indicate 0.0327 s/frame for ReGate-Track; final throughput will be remeasured under identical hardware before submission.

Qualitative examples (Figure 2) illustrate two roles of ReGate-Track: suppressing target hallucination during thorax absence and exposing boundary cases where aggressive fallback can degrade an otherwise accurate raw Base-Tracker. These examples motivate conservative correction: CRM states should inform observability and SMA memory admission, but disagreement alone should not force output replacement.

## Discussion

The results suggest that ReGate-Track can provide an interpretable safety layer around strong foundation-model trackers. The key design choice is conservative intervention: most abnormal frames should be observed or handled through SMA/MemGate rather than immediately replaced. This is relevant for MRI-Guided Radiotherapy, where false-positive correction may be harmful and online methods cannot use future frames.

The current CRM/CFG policy is rule-based and should be interpreted as a reliability framework rather than a fully learned failure detector. Future work should calibrate reliability scores across anatomy and scanners, improve Zero-Fallback candidate quality, and evaluate latency and robustness in treatment-like workflows.

## Conclusion

ReGate-Track augments SAM2/MedSAM2-style MR-linac target tracking by regulating memory updates through CRM-guided SMA/MemGate and limiting correction through CFG to high-confidence failures. This provides an interpretable causal safety layer for online MRI-Guided Radiotherapy tracking.

## Table 1. Local TrackRAD labeled evaluation

| Method | N | Dice | CD (mm) | HD95 (mm) | MASD (mm) | Low-Dice cases | Raw | Corr./fallback |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Raw Base-Tracker | 88 | 0.8997 | 6.5653 | 8.1407 | 6.2123 | 6 | - | - |
| ZeroTune current | 88 | 0.8842 | 5.3733 | 7.4613 | 4.9534 | 8 | - | - |
| ReGate-Track | 88 | 0.9035 | 5.1758 | 6.7514 | 4.8045 | 3 | 0.9486 | 0.0383 |

## Figure Captions

**Figure 1. Architecture of ReGate-Track.** The model receives a 2D/3D MR-linac image sequence and an initial first-frame target mask instance. The Base-Tracker, implemented using a fine-tuned SAM2/MedSAM2 backbone, extracts image features and produces a raw mask candidate for each online frame. The CRM computes causal reliability cues from the current candidate and admitted history, including area consistency, IoU overlap, and motion vectors. Green, Yellow, and Red routes represent reliable, uncertain, and high-risk states, respectively. SMA/MemGate controls stable memory admission, while CFG prevents automatic replacement and permits Zero-Fallback or empty-output handling only for high-confidence catastrophic failures. The final output is the causal online target mask generated without future-frame information.

**Figure 2. Representative MR-linac tracking cases.** Temporal windows compare the raw Base-Tracker and ReGate-Track outputs at t-2, t, and t+2 around selected failure frames. Ground truth contours are overlaid in green, raw Base-Tracker contours in red, and ReGate-Track contours in blue. Red dashed boxes mark hallucinated or degraded mask regions, highlighting how failure patterns evolve online and how conservative reliability gating affects output correction.

## Acknowledgements

TBD. Include TrackRAD challenge/data acknowledgements and funding or lab support if applicable.

## References

1. Kirillov A, Mintun E, Ravi N, et al. Segment Anything. arXiv:2304.02643, 2023.

2. Ravi N, Gabeur V, Hu YT, et al. SAM 2: Segment Anything in Images and Videos. arXiv:2408.00714, 2024.

3. Ma J, He Y, Li F, Han L, You C, Wang B. Segment anything in medical images. Nature Communications. 2024;15:654.

4. Wang Y, Fan Y, Zhao Y, et al. TrackRAD2025 challenge dataset: real-time tumor tracking for MRI-guided radiotherapy. Medical Physics. 2025.

5. Blocker TJ, Gorts PAW, Wang Y, et al. MRIgRT real-time target tracking: TrackRAD2025 challenge report. Medical Image Analysis. 2026;112:104134.
