# HOLOHI reproducible analysis toolkit

This toolkit is designed for the analysis plan:
Original HoloSoma 80k vs tuned HoloSoma 80k.

It does not train or deploy policies. It reads checkpoints/logs/telemetry and writes
auditable CSV/JSON/Markdown/PNG outputs.

## Scripts

1. `01_audit_checkpoints.py`
   - SHA256 for PT/ONNX
   - checks `global_step` / `iteration`
   - extracts and flattens `experiment_config`
   - compares original vs tuned config field-by-field
   - validates ONNX and reports input/output metadata
   - writes config JSON/Markdown and artifact manifest

2. `02_extract_training.py`
   - parses HoloSoma console metric blocks
   - builds a canonical time series
   - computes identical trailing checkpoint windows
   - statistics: mean, population SD, median, min, max
   - optional CV only for strictly positive metrics with non-negligible mean
   - writes CSV + provenance JSON

3. `03_compare_experiments.py`
   - merges original and tuned checkpoint summaries
   - produces absolute differences
   - percentage differences only for metrics where that interpretation is sensible
   - identifies the training-metric leader by a predeclared rule:
     highest rolling mean reward, then episode length, then linear tracking
   - produces learning-curve figures
   - marks tuned resume boundaries

4. `04_control_metrics.py`
   - reads Classic MuJoCo telemetry
   - computes RMSE/MAE/steady-state error/IAE/ISE/ITAE
   - computes base stability, stance/hip-roll, action effort and falls
   - writes trial-level and policy-level CSV summaries

## Important interpretation rule

The original and tuned policies do not use identical reward weights. Therefore raw
total reward should not be used as direct behavioral evidence across reward
configurations. It is primarily a training diagnostic. If HoloSoma logs weighted
reward components, `rew_tracking_lin_vel` is also scale-confounded by the
2.0 -> 2.2 weight change.

The direct Classic MuJoCo tracking/posture/stability measurements are the primary
evidence for deciding whether the tuned controller is better.

## Typical usage

Run using the same HoloSoma Python environment used for validation.

### 1. Audit final checkpoints

```bash
python 01_audit_checkpoints.py \
  --original-pt /path/to/original/model_0080000.pt \
  --original-onnx /path/to/original/model_0080000.onnx \
  --tuned-pt /path/to/tuned/model_0080000.pt \
  --tuned-onnx /path/to/tuned/model_0080000.onnx \
  --out-dir outputs/validation/original-vs-tuned/audit
```

### 2. Extract original training log

```bash
python 02_extract_training.py \
  --segment original:/path/to/original_console.log::80000 \
  --out-prefix outputs/validation/original-vs-tuned/original \
  --first-checkpoint 5000 --last-checkpoint 80000 \
  --checkpoint-interval 5000 --window 500 \
  --expected-log-interval 10
```

### 3. Extract tuned canonical trajectory

Use one `--segment` per branch. Boundary syntax is:
`NAME:PATH:MIN_EXCLUSIVE:MAX_INCLUSIVE`.

```bash
python 02_extract_training.py \
  --segment original:/path/to/tuned_initial.log::30000 \
  --segment resume30k:/path/to/tuned_resume30_50.log:30000:50000 \
  --segment resume50k:/path/to/tuned_resume50_80.log:50000:80000 \
  --out-prefix outputs/validation/original-vs-tuned/tuned \
  --first-checkpoint 5000 --last-checkpoint 80000 \
  --checkpoint-interval 5000 --window 500 \
  --expected-log-interval 10
```

### 4. Compare

```bash
python 03_compare_experiments.py \
  --original-summary outputs/validation/original-vs-tuned/original_checkpoint_summary.csv \
  --tuned-summary outputs/validation/original-vs-tuned/tuned_checkpoint_summary.csv \
  --original-timeseries outputs/validation/original-vs-tuned/original_training_timeseries.csv \
  --tuned-timeseries outputs/validation/original-vs-tuned/tuned_training_timeseries.csv \
  --out-dir outputs/validation/original-vs-tuned/comparison \
  --tuned-resume-boundary 30000 \
  --tuned-resume-boundary 50000
```

### 5. Deployment telemetry

```bash
python 04_control_metrics.py \
  --telemetry deployment_telemetry.csv \
  --out-dir outputs/validation/original-vs-tuned/deployment
```

## Reproducibility

For the report, archive:
- the four scripts,
- all generated CSV/JSON/Markdown outputs,
- SHA256 hashes of source logs/checkpoints/ONNX,
- the exact telemetry CSV used for deployment analysis.
