# Figure 1 Caption

## Asset Files

- `figures/figure1_reliability_gated_pipeline.png`
- `figures/figure1_reliability_gated_pipeline.svg`
- `make_figure1_pipeline.py`

## Short Caption

Reliability-gated online MR-linac target tracking framework. A fine-tuned SAM2/MedSAM2-style tracker generates the primary mask from the MR-linac image sequence and first-frame target mask. A causal reliability monitor evaluates current and historical mask consistency, routes reliable frames to memory update, treats uncertain frames with selective memory admission, and restricts correction or absence handling to high-confidence catastrophic failures.

## Extended Caption

Overview of the proposed causal reliability-gated tracking framework for MRI-guided radiotherapy. The fine-tuned SAM2/MedSAM2-style tracker remains the primary prediction source. The reliability monitor evaluates each frame using only current-frame and historical cues, including mask area consistency, temporal overlap, center displacement, component structure, and consecutive warning state. Green frames are emitted and written to stable memory; Yellow frames are emitted with selective memory admission; Red frames are emitted raw by default and trigger correction only when catastrophic failure evidence is present. This conservative design aims to preserve strong tracker performance while reducing drift propagation and unnecessary fallback intervention.

## Main Message

Use this figure to show that the method is not a new backbone and not an aggressive fallback cascade. The contribution is the online reliability layer controlling memory admission and rare high-confidence correction.
