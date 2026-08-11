# TrackRAD-ZeroTune

Causal zero-tune tracking pipeline for TrackRAD2025.

The project goal is method innovation and generalization rather than
TrackRAD-specific fine-tuning. The online route uses only the current and past
frames. Offline branches are kept separate for analysis, pseudo labels, and
upper-bound studies.

## Online Causal Pipeline

The default route is challenge-compatible and causal: it uses SAM2 forward
propagation, cold-start/adaptive drift detection, and cascaded TV-L1 or
last-stable fallback. It does not use future frames, bidirectional propagation,
full-sequence CoTracker, or DINO scoring.

Current main route:

```text
SAM2 causal propagation
-> cold-start / rolling adaptive drift gate
-> Red / Yellow / Green decision
-> conservative SAM2 re-acquire
-> SENTRY-like stable update admission
-> thorax target absence / re-entry handling
-> targeted raw relocation rescue
-> TV-L1 or last-stable fallback
-> prediction.mha
```

```powershell
python local_run.py --case A_001 --max-frames 5 --device cpu --save-intermediates
```

Key online controls:

```powershell
python local_run.py --case A_001 `
  --gate-mode coldstart_adaptive `
  --coldstart-frames 5 `
  --hybrid-frames 10 `
  --rolling-window 8 `
  --max-continuous-red 5 `
  --lost-mode hold `
  --trusted-iou-min 0.90 `
  --trusted-area-min 0.85 `
  --trusted-area-max 1.15 `
  --collapse-area-min 0.80 `
  --collapse-iou-max 0.94 `
  --raw-relocation-rescue
```

The main debug file is `fusion_debug.csv`. It records gate mode, Green/Yellow/Red
decisions, rolling statistics, continuous Red count, lost mode, accepted source,
whether the frame updated stable tracking statistics, and whether a high-IoU
trusted-stable override promoted an otherwise Yellow frame to Green. The trusted
override prevents stale stable centers from making temporally smooth masks stay
Yellow forever.

The collapse gate promotes clear area shrinkage to Red when the area ratio drops
below `--collapse-area-min` and temporal IoU is not high enough. This catches
late-frame mask collapse and routes it through the lightweight fallback branch.

The targeted raw relocation rescue is enabled by default, but is conservative:
it only accepts a Red-frame raw SAM2 mask when it has partial overlap with the
previous accepted mask, sufficient raw temporal continuity, plausible area, and
a large center jump. It is disabled for thorax by default to avoid confusing
target disappearance with recovery.

The SENTRY-like stable update admission separates "can output this mask" from
"can write this mask into stable history". By default it only lets non-thorax
`sam2_red_reacquire` masks update the stable anchor when the candidate has
plausible seed-area ratio, enough raw temporal continuity, and a clean connected
component. This is designed to recover stale-anchor cases such as `A_026` while
rejecting small unsafe re-acquire updates such as `C_022`.

Default relocation thresholds:

| Parameter | Default | Meaning |
| --- | ---: | --- |
| `--raw-relocation-prev-iou-min` | `0.05` | Require a weak but nonzero link to the previous accepted mask. |
| `--raw-relocation-prev-iou-max` | `0.20` | Require clear stale-anchor drift. |
| `--raw-relocation-temporal-iou-min` | `0.10` | Reject sudden one-frame raw SAM2 jumps. |
| `--raw-relocation-area-min` | `0.80` | Lower seed-area ratio bound. |
| `--raw-relocation-area-max` | `2.00` | Upper seed-area ratio bound. |
| `--raw-relocation-center-min` | `18.0` | Minimum center jump from the previous accepted mask. |
| `--raw-relocation-thorax-min-red` | `999` | Effectively disables thorax relocation by default. |

Default stable update admission thresholds:

| Parameter | Default | Meaning |
| --- | ---: | --- |
| `--stable-update-admission` | enabled | Enable separate stable-memory admission. |
| `--admission-nonthorax-only` | enabled | Do not use this admission path for thorax by default. |
| `--admission-reacquire-seed-area-min` | `1.00` | Reject small red re-acquire masks as stable anchors. |
| `--admission-reacquire-seed-area-max` | `1.50` | Reject oversized red re-acquire masks as stable anchors. |
| `--admission-reacquire-temporal-iou-min` | `0.65` | Require raw SAM2 temporal continuity. |
| `--admission-component-min` | `0.95` | Require a clean dominant component. |

## Current Evaluation Snapshot

Latest true end-to-end CUDA run:

| Metric | Previous Mainline | Current Mainline | Delta |
| --- | ---: | ---: | ---: |
| Cases | 88 | 88 | - |
| Mean Dice | 0.8836 | 0.8842 | +0.0006 |
| Mean Center Distance | 5.3868 px | 5.3733 px | -0.0135 px |
| Runtime per frame | 0.1366 s | 0.1440 s | +0.0074 s |
| Improved / Worse / Same | - | `2 / 0 / 86` | - |

Changed cases:

| Case | Region | Dice Delta | Center Distance Delta |
| --- | --- | ---: | ---: |
| `A_026` | abdomen | +0.0139 | -0.19 px |
| `C_002` | abdomen | +0.0423 | -1.00 px |

Cached re-gate audit against the same-script control:

| Metric | Control | Main Candidate | Delta |
| --- | ---: | ---: | ---: |
| Cases | 88 | 88 | - |
| Mean Dice | 0.882740 | 0.885101 | +0.002361 |
| Mean Center Distance | 5.3693 px | 5.3075 px | -0.0618 px |
| Improved / Worse / Same | - | `2 / 0 / 86` | - |

Changed cases:

| Case | Region | Dice Delta | Center Distance Delta |
| --- | --- | ---: | ---: |
| `A_026` | abdomen | +0.1901 | -5.10 px |
| `C_002` | abdomen | +0.0177 | -0.34 px |

The more aggressive experiment that forces every `sam2_red_reacquire` result to
update the stable anchor is rejected for the online default because it produces a
small regression in `C_022`. It also explains why the cached audit gain on
`A_026` is larger than the true end-to-end gain: the accepted online default
keeps the safer stable-anchor policy.

Current SENTRY-like cached audit:

| Metric | Control | Stable Admission | Delta |
| --- | ---: | ---: | ---: |
| Mean Dice | 0.885101 | 0.885149 | +0.000048 |
| Mean Center Distance | 5.3075 px | 5.3060 px | -0.0015 px |
| Improved / Worse / Same | - | `1 / 0 / 87` | - |

Changed case:

| Case | Region | Dice Delta | Center Distance Delta |
| --- | --- | ---: | ---: |
| `A_026` | abdomen | +0.0042 | -0.13 px |

## Fixed Experiment Set

Run the five local training cases used for method development:

```powershell
python run_experiments.py --device cpu --max-frames 20 --save-intermediates
```

Outputs are written to `outputs_experiments`, including per-case `metrics.json`
and a combined `summary.csv`.

## Offline Research Pipeline

Offline tools are for research only. They are not part of the Grand Challenge
online submission path.

Build high-confidence pseudo labels from agreement between forward SAM2,
backward/bidirectional SAM2, and optionally CoTracker masks:

```powershell
python offline_pseudo_label.py `
  --forward outputs\A_001\sam2_branch.mha `
  --backward path\to\offline_backward.mha `
  --cotracker path\to\offline_cotracker.mha `
  --output-dir outputs_offline\A_001 `
  --threshold 0.90
```

The pseudo-label tool writes `pseudo_label.mha`,
`pseudo_label_confidence.csv`, and `pseudo_label_case_summary.json`.

Run the offline backward SAM2 branch and create forward/backward pseudo labels:

```powershell
python offline_backward_sam2.py --device cuda --make-pseudo-labels
python summarize_pseudo.py
```

`offline_backward_sam2.py` reverses each video, seeds SAM2 with the last mask
from the last non-empty forward prediction, reverses predictions back to the
original timeline, pads frames after the seed with empty masks, and writes
`backward_sam2.mha`. This is offline-only and must not be used in the online
Grand Challenge path.

Prepare or rasterize an offline CoTracker boundary-point branch:

```powershell
python offline_cotracker_branch.py `
  --frames ..\Reproduce\data\trackrad2025_labeled_training_data\A_001\images\A_001_frames.mha `
  --first-mask ..\Reproduce\data\trackrad2025_labeled_training_data\A_001\targets\A_001_first_label.mha `
  --tracked-points path\to\cotracker_tracks.npy `
  --output outputs_offline\A_001\cotracker_branch.mha
```

If `--tracked-points` is omitted, the script saves sampled seed boundary points
and exits with a clear message. CoTracker weights are intentionally not required
by the online pipeline.

## Grand Challenge Entry

`process.py` is the container entrypoint. It scans `/input` for the frame stack
and first-label MHA files, reads optional metadata JSON files, calls
`model.run_algorithm(frames, target, frame_rate, magnetic_field_strength,
scanned_region)`, and writes the prediction to
`/output/images/trackrad-tracking/<input-name>.mha`.

`model.py` exposes `run_algorithm(frames, target, frame_rate,
magnetic_field_strength, scanned_region)`. The entrypoint uses the online causal
pipeline only and clears CUDA cache after each case when PyTorch/CUDA are
available.

Build and export the Grand Challenge container locally before uploading it on
the challenge website:

```powershell
docker build -t trackred-hybrid:latest .
docker save -o trackred-hybrid.tar trackred-hybrid:latest
```

The Dockerfile installs SAM2 dependencies, clones SAM2 into `/opt/sam2`, downloads
`sam2.1_hiera_t.yaml` with the uploaded fine-tuned `model.pt`, and sets the corresponding `ZEROTUNE_*` environment
variables for the container.

Useful status documents:

- `reports/current_project_status.md`
- `reports/labeled_eval_full_cuda_summary.md`
- `reports/failure_analysis_and_recovery_experiments.md`
"# TrackRED-hybrid2" 


## TrackRAD Grand Challenge Upload

This repository follows the TrackRAD Grand Challenge algorithm-container layout used by the reference `grand_challenge_submission` package.

Important interface paths:

- Input image series: `/input/images/mri-linacs/*.mha`
- Input first target: `/input/images/mri-linac-target/*.mha`
- Metadata: `/input/frame-rate.json`, `/input/b-field-strength.json`, `/input/scanned-region.json`
- Output prediction: `/output/images/mri-linac-series-targets/output.mha`

Grand Challenge upload workflow:

1. Push this repository with the root `Dockerfile` to GitHub.
2. Install/enable the Grand Challenge GitHub app for the repository.
3. Create an Algorithm from the GitHub repository, or create a release/tag if the page asks for one.
4. Upload model weights separately on the Algorithm `Models` page. The tarball should contain a single file named `model.pt`; Grand Challenge extracts it to `/opt/ml/model/model.pt`.
5. Wait until the container becomes `Active`.
6. Submit the Algorithm to the `Post-challenge` phase.

The Dockerfile installs SAM2 during image build, uses `configs/sam2.1/sam2.1_hiera_t.yaml`, and reads the checkpoint from `/opt/ml/model/model.pt`; do not commit model weights or local `.mha` outputs to GitHub.


## MedSAM2 external-data generalization

The repository now includes a patient-isolated CAMUS/RVENet evaluation pipeline, an anatomy-independent drift gate, causal recovery selection, and a MedSAM2 adapter that controls whether each predicted frame is written to model memory.

Start with the Chinese guide: [reports/medsam2_external_evaluation_guide.md](reports/medsam2_external_evaluation_guide.md).

The command entry point is medsam2_external_eval.py with prepare, infer, calibrate, evaluate, and report subcommands. External-data performance is intentionally not claimed until the datasets and pinned MedSAM2 weights have actually been run.

