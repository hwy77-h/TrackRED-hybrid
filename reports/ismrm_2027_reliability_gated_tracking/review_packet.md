# ISMRM 2027 Review Packet

Working title: **Reliability-Gated Online Target Tracking for MRI-Guided Radiotherapy**

This packet is intended for advisor/coauthor review. The full editable abstract is in `abstract_ismrm_ready_draft.md`.

## Main Assets

- Abstract draft: `abstract_ismrm_ready_draft.md`
- Figure 1 pipeline: `figures/figure1_reliability_gated_pipeline.png`
- Figure 2 qualitative panel: `figures/figure2_trackrad_overlay_panel.png`
- Table 1 source: `final_trackrad_table.md`
- References: `references.md`

## One-Sentence Contribution

We add a causal reliability layer around a fine-tuned SAM2/MedSAM2-style tracker for MR-linac target tracking, using reliability monitoring, memory admission, and catastrophic-only correction to improve interpretability and reduce drift propagation risk.

## Key Quantitative Claim

On the local TrackRAD 88-case labeled evaluation, the reliability-gated hybrid improved mean Dice from `0.8997` to `0.9035`, reduced Dice `<0.80` cases from `6` to `3`, and used correction/fallback on only `3.83%` of frames. Distances are reported in mm after confirming TrackRAD in-plane spacing was approximately 1.0 x 1.0 mm across the 88 labeled cases.

## Key Caution

The current paper-facing 88-case table is from the existing local reliability-gated hybrid result. If the final submission claims the conservative online v1.1 method specifically, a clean 88-case rerun should be completed before submission.

## Advisor Feedback Decisions

1. Keep `MRI-Guided Radiotherapy` in the title; mention MR-linac systems explicitly in the Synopsis/Introduction.
2. Move CAMUS out of the main abstract claim and retain it only as internal supporting material if space allows.
3. Include runtime/fps after same-hardware remeasurement; current local timing is preliminary only.
4. Keep TrackRAD references [4] and [5] as the primary dataset/challenge citations.

## Next Action Items

1. Remeasure runtime on one fixed GPU and report seconds/frame or fps.
2. Re-export the review DOCX/PDF and visually check Table 1 for no hard word breaks.
3. Send the updated review packet to advisor for the next pass.
