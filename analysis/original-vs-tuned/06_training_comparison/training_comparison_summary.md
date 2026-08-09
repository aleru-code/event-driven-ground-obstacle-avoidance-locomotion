# Original vs Tuned HoloSoma training comparison

## Interpretation rules

- Total reward is used only as a within-run training diagnostic because the reward configuration differs.
- Raw linear and angular tracking rewards are used for cross-run training-side tracking comparisons.
- Raw pose is not treated as a common posture metric because the tuned policy changes the internal hip-roll pose weights.
- Logging windows are temporally correlated observations, not independent RL training replicates; no inferential p-values are used.
- Final locomotion claims require identical MuJoCo deployment tests with actual velocity, stability, posture, and control-effort telemetry.

## Fixed-budget comparison: 80k

| Metric | Original | Tuned | Tuned - Original | % vs Original |
|---|---:|---:|---:|---:|
| Average episode length | 975.952 | 939.085 | -36.8666 | -3.78% |
| Raw linear-tracking reward | 20.0456 | 21.3515 | 1.30595 | 6.51% |
| Raw angular-tracking reward | 25.7661 | 23.3059 | -2.46013 | -9.55% |
| Raw angular-velocity-XY penalty | 25.8453 | 25.7413 | -0.103976 | -0.40% |
| Raw orientation penalty | 0.349827 | 0.361243 | 0.0114157 | 3.26% |
| Raw action-rate penalty | 143.811 | 136.277 | -7.53431 | -5.24% |
| Raw feet-phase reward | 40.0769 | 38.1891 | -1.88781 | -4.71% |
| Raw close-feet penalty | 0.282581 | 0.222073 | -0.0605079 | -21.41% |
| Raw feet-orientation penalty | 6.14117 | 6.06872 | -0.0724467 | -1.18% |
| Raw alive reward | 48.9692 | 46.4264 | -2.54278 | -5.19% |
| Action clipping fraction | 0 | 0 | 0 | NA |

## Within-run reward-selected deployment candidates

| Experiment | Checkpoint | Own-objective reward | Episode length | Raw linear | Raw angular |
|---|---:|---:|---:|---:|---:|
| Original | 55000 | 141.961 | 972.552 | 21.563 | 25.6545 |
| Tuned | 65000 | 135.479 | 963.255 | 22.3563 | 24.497 |

These checkpoints are screening candidates, not final winners.

## Metric-wise best checkpoints

| Metric | Original checkpoint | Original value | Tuned checkpoint | Tuned value | Tuned - Original |
|---|---:|---:|---:|---:|---:|
| Raw linear tracking | 55000 | 21.563 | 75000 | 22.3992 | 0.836229 |
| Raw angular tracking | 50000 | 26.2025 | 70000 | 24.5319 | -1.67065 |
| Episode length | 70000 | 985.656 | 65000 | 963.255 | -22.4009 |
