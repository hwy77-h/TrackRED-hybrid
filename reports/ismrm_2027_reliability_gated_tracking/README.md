# ISMRM 2027 Submission Package

Working title: **Reliability-Gated Online Target Tracking for MRI-Guided Radiotherapy**

This folder collects the ISMRM 2027 standard abstract materials for the TrackRAD/MedSAM2 hybrid project. The submission story is framed around a causal online reliability layer for MR-linac target tracking, not around leaderboard engineering.

## Target Venue

- Venue: ISMRM & ISMRT Annual Meeting & Exhibition 2027
- Location: Vancouver, BC, Canada
- Meeting dates: 08-13 May 2027
- Abstract deadline: 28 October 2026
- Source checked: ISMRM future annual meetings page, 2026-07-31

## Files

- `abstract_draft.md`: first ISMRM-style abstract draft.`r`n- `abstract_ismrm_ready_draft.md`: compressed ISMRM-ready draft with Table 1 and Figure captions.
- `results_summary.md`: clean quantitative evidence and interpretation.
- `figure_plan.md`: planned figures, captions, and a pipeline diagram draft.`r`n- `figure1_caption.md`: generated Figure 1 assets and caption text.
- `timeline_checklist.md`: work plan through submission.`r`n- `references.md`: working reference list for SAM/SAM2/MedSAM and TrackRAD citations.

## Core Message

Fine-tuned SAM2/MedSAM2-style trackers are strong for MR-linac target propagation, but online treatment workflows need explicit reliability control. The proposed method adds a causal reliability monitor that regulates memory updates and limits correction to high-confidence catastrophic failures, improving interpretability and reducing drift propagation risk.

## Current Positioning

- Primary dataset/story: TrackRAD labeled 88-case evaluation.
- Supporting analysis: CAMUS hard-case external evaluation, used to motivate conservative memory admission and avoid overclaiming.
- Primary claim: reliability-gated online safety layer, not a replacement for the strong tracker backbone.

- eview_packet.md: advisor/coauthor review packet.
- ismrm_2027_reliability_gated_tracking_review.docx: Word review draft for advisor/coauthor feedback.
- ismrm_2027_reliability_gated_tracking_review.pdf: PDF review draft for quick sharing.
- make_review_docx.py / make_review_pdf.py: reproducible review-draft builders.
