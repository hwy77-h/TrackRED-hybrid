# Hybrid TrackRAD1st Gate Artifacts Index

## Final artifacts

- `hybrid_trackrad1st_gate.py`: final hybrid evaluator. It reads cached TrackRAD1st and ZeroTune predictions, applies the causal ZeroTune safety gate, and writes hybrid masks plus metrics.
- `outputs_hybrid_trackrad1st_gate_v4/`: final 88-case output directory.
- `reports/hybrid_trackrad1st_gate_report.md`: final v4 report and baseline comparison.
- `reports/hybrid_remaining_case_diagnostics.md`: diagnostics for the remaining low-Dice cases after the main hybrid pass.

## Final v4 result

| Method | Cases | Mean Dice | Mean Center Distance | Mean HD95 | Mean MASD | Dice < 0.80 |
|---|---:|---:|---:|---:|---:|---:|
| TrackRAD1st raw | 88 | 0.8997 | 6.5653 | 8.1407 | 6.2123 | 6 |
| ZeroTune current | 88 | 0.8842 | 5.3733 | 7.4613 | 4.9534 | 8 |
| Hybrid TrackRAD1st + gate v4 | 88 | 0.9034 | 5.1829 | 6.7582 | 4.8093 | 3 |

## Intermediate artifacts

- `outputs_hybrid_trackrad1st_gate/`: v1 baseline hybrid gate output.
- `outputs_hybrid_trackrad1st_gate_v2/`: thorax Yellow empty-evidence experiment.
- `outputs_hybrid_trackrad1st_gate_v3/`: thorax consecutive empty-evidence experiment.
- `outputs_hybrid_trackrad1st_gate_v4_smoke/`: v4 smoke-case validation output.
- `reports/hybrid_trackrad1st_gate_v2_report.md`: v2 intermediate report.
- `reports/hybrid_trackrad1st_gate_v3_report.md`: v3 intermediate report.
- `reports/hybrid_trackrad1st_gate_v3_projection.md`: v3 projection notes.
- `reports/hybrid_trackrad1st_gate_v4_smoke_report.md`: v4 smoke-case report.

## Diagnostic artifacts

- `sentry_agreement_analyzer.py`: optional diagnostic helper used to inspect agreement patterns.
- `reports/sentry_agreement_case_summary.csv`: diagnostic case summary.
- `reports/sentry_agreement_frame_debug.csv`: diagnostic frame-level output.
- `reports/sentry_agreement_failure_notes.md`: diagnostic notes.

## Verification

- `python -m py_compile hybrid_trackrad1st_gate.py`
- `python -m unittest discover -s tests`
