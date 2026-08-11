# Figure and Table Plan

## Figure 1: Reliability-Gated Tracking Pipeline

Purpose: explain the method in one visual.

Suggested caption:

> Overview of the proposed causal reliability-gated tracking framework. A fine-tuned SAM2/MedSAM2-style tracker provides the primary target mask for each MR-linac frame. A reliability monitor evaluates temporal and shape consistency using only current and historical information. Reliable frames update stable history, uncertain frames are emitted but treated cautiously, and correction is applied only for high-confidence catastrophic failures.

Draft diagram:

```mermaid
flowchart LR
    A["MR-linac image sequence"] --> B["Fine-tuned SAM2 / MedSAM2 tracker"]
    C["First-frame target mask"] --> B
    B --> D["Raw tracker mask"]
    D --> E["Causal reliability monitor"]
    E --> F["Green: output + update memory"]
    E --> G["Yellow: output + selective memory"]
    E --> H["Red: output raw by default"]
    H --> I["Catastrophic failure?"]
    I -->|No| J["Freeze / avoid stable-history update"]
    I -->|Yes| K["Correction / absence handling"]
    F --> L["Final online target mask"]
    G --> L
    J --> L
    K --> L
```


Generated assets:

- `figures/figure1_reliability_gated_pipeline.png`
- `figures/figure1_reliability_gated_pipeline.svg`
- `figure1_caption.md`
- `make_figure1_pipeline.py`
## Figure 2: TrackRAD Qualitative Panels

Purpose: show why conservative reliability gating matters.

Recommended panels:

- `training/A_013`: thorax hallucination / target absence handling.
- `testing/A_018`: successful correction with conservative safety logic.
- `training/A_026`: hard abdomen failure boundary where recovery remains limited.
- `testing/C_017`: cautionary case showing why aggressive fallback can harm.

Panel layout:

| Row | Content |
|---|---|
| Row 1 | MR frame + ground truth contour |
| Row 2 | Raw fine-tuned tracker contour |
| Row 3 | Old invasive hybrid or fallback contour |
| Row 4 | Conservative reliability-gated output contour |

Suggested contour colors:

- Ground truth: green
- Raw tracker: red
- Fallback/old hybrid: orange
- Conservative hybrid: blue

## Figure 3: Reliability Timeline

Purpose: make the method interpretable.

Recommended timeline fields:

- Frame index
- Dice or center distance if ground truth is available
- Gate state: Green / Yellow / Red
- Reliability score
- Correction applied
- Memory written

Suggested caption:

> Frame-level reliability timeline for representative MR-linac sequences. The reliability gate separates uncertain tracking states from high-confidence catastrophic failures, allowing most raw tracker masks to pass through while preventing unreliable frames from contaminating stable history.

## Table 1: Main Quantitative Results

Columns:

- Method
- Cases
- Dice
- Center distance
- HD95
- MASD
- Dice < 0.80
- Accepted raw-tracker ratio
- Correction ratio

Table note:

> Values are computed on the labeled TrackRAD evaluation set. The reliability-gated hybrid uses only current and historical frames.

## Optional Supporting Figure: CAMUS Memory-Blocking Analysis

Purpose: support the conservative memory policy.

Use one example from:

- `reports/figures/camus_memory_block_failures/`

Recommended story:

> Assistant disagreement can identify uncertain frames, but disagreement alone should not automatically block MedSAM2 memory. Selective Yellow memory admission avoided degradation on the CAMUS hard-case subset.
