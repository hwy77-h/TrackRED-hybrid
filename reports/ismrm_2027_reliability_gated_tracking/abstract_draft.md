# Reliability-Gated Online Target Tracking for MRI-Guided Radiotherapy

## Authors

TBD

## Affiliations

TBD

## Synopsis

Online target tracking is important for MRI-guided radiotherapy, but strong segmentation trackers can still suffer from drift, mask collapse, and hallucination. We propose a conservative reliability-gated tracking framework built on a fine-tuned SAM2/MedSAM2-style tracker. The method uses causal temporal and shape cues to monitor mask reliability, regulate memory updates, and trigger correction only under high-confidence catastrophic failures. Experiments on MR-linac target tracking data show that reliability gating can preserve the strong baseline tracker while reducing unnecessary intervention and improving interpretability. These results support reliability-aware tracking as an online safety layer for MR-guided treatment workflows.

## Introduction

MRI-guided radiotherapy and MR-linac systems enable repeated imaging during treatment, creating an opportunity for online target tracking and motion-aware guidance. Recent foundation-model-based segmentation trackers, including SAM2/MedSAM2-style models, can propagate a first-frame target annotation through image sequences with strong average accuracy. However, clinical online workflows require more than high average Dice: a tracker should also detect unreliable frames, avoid propagating corrupted memory, and handle rare catastrophic failures such as target hallucination, mask collapse, or sudden spatial drift.

We propose a conservative reliability-gated tracking framework for online MR-linac target segmentation. The method keeps the fine-tuned tracker as the primary prediction source and adds a causal reliability monitor that controls memory admission and correction. The goal is to improve robustness and interpretability while avoiding the false-positive corrections observed with more aggressive fallback strategies.

## Materials and Methods

The proposed framework receives a 2D MR-linac image sequence and a binary target mask on the first frame. A fine-tuned SAM2/MedSAM2-style tracker produces the primary mask sequence. For each subsequent frame, a reliability monitor evaluates the current mask using only current-frame and historical information, including area ratio, previous-frame mask overlap, center displacement, connected-component compactness, seed-area consistency, and consecutive warning state.

Frames are assigned to reliability states. Reliable frames are emitted and admitted into stable history. Uncertain frames are emitted unchanged but may be excluded from stable-history updates, preventing unreliable masks from contaminating later propagation. High-risk frames do not automatically trigger replacement; correction is allowed only when multiple cues indicate catastrophic failure, such as repeated area collapse with very low temporal overlap, severe center displacement, abnormal component structure, or sustained target absence evidence. This conservative policy differs from invasive hybrid fallback by making non-intervention the default action.

Performance was evaluated with Dice similarity coefficient, center distance, Hausdorff distance 95% (HD95), mean average surface distance (MASD), low-Dice case counts, and intervention ratios. TrackRAD labeled sequences were used for the main quantitative analysis. A CAMUS hard-case external analysis was used as a supporting reliability study to examine when memory blocking helps or harms a strong MedSAM2 baseline.

## Results

On the TrackRAD labeled 88-case evaluation, the reliability-gated hybrid preserved the strong raw tracker performance while reducing severe low-quality cases in the local evaluation. Compared with the raw fine-tuned tracker, the hybrid gate improved mean Dice from 0.8997 to 0.9035 and reduced Dice < 0.80 cases from 6 to 3. Center distance, HD95, and MASD also improved in the local labeled evaluation. The accepted raw-tracker ratio was 0.9486, while fallback/correction use remained limited at 0.0383, supporting the conservative design goal.

External CAMUS hard-case analysis showed that assistant disagreement is useful for observability but should not automatically block MedSAM2 memory. A selective Yellow-memory policy preserved the MedSAM2 baseline, whereas blanket non-Green memory blocking caused avoidable degradation. This supports the final design choice: reliability signals should guide cautious memory admission and failure analysis, while output correction should remain rare and high-confidence.

## Discussion

The results suggest that online reliability gating can provide a useful safety layer around strong foundation-model trackers. The most important design choice is conservative intervention: many apparent anomalies should be logged or excluded from stable history rather than immediately replaced by a fallback prediction. This is especially relevant for MR-guided radiotherapy, where false-positive corrections may be as harmful as missed corrections. The CAMUS analysis further shows that reliability states are dataset- and evidence-dependent; disagreement between two models alone is insufficient to prove that the stronger tracker is wrong.

The current method remains rule-based and should be interpreted as a reliability framework rather than a fully learned failure detector. Future work should improve candidate quality, calibrate reliability scores across anatomy and scanners, and prospectively evaluate latency and robustness in treatment-like workflows.

## Conclusion

A conservative reliability gate can augment SAM2/MedSAM2-style MR-linac target tracking by regulating memory updates and limiting correction to high-confidence failures. This provides an interpretable causal safety layer for online MRI-guided radiotherapy tracking.

## Acknowledgements

TBD. Include TrackRAD challenge/data acknowledgements and funding/lab support if applicable.

## References

TBD. Suggested references include SAM, SAM2, MedSAM/MedSAM2, MR-linac target tracking, and the TrackRAD challenge/dataset reference.
