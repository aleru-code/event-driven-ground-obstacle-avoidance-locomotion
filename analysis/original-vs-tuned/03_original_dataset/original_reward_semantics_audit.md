# Original reward logging semantics audit

This compares TensorBoard `Episode/rew_*` against `RawEpisode/raw_rew_*` at matching training iterations.

| Metric | Expected weight | Median Episode/Raw ratio | Samples | Consistent |
|---|---:|---:|---:|:---:|
| `tracking_lin_vel` | 2 | 0.04 | 7893 | NO |
| `tracking_ang_vel` | 1.5 | 0.03 | 7893 | NO |
| `penalty_ang_vel_xy` | -1 | -0.02 | 7893 | NO |
| `penalty_orientation` | -10 | -0.2 | 7893 | NO |
| `penalty_action_rate` | -2 | -0.04 | 7893 | NO |
| `feet_phase` | 5 | 0.1 | 7893 | NO |
| `pose` | -0.5 | -0.01 | 7893 | NO |
| `penalty_close_feet_xy` | -10 | -0.2 | 7457 | NO |
| `penalty_feet_ori` | -5 | -0.1 | 7893 | NO |
| `alive` | 10 | 0.199998 | 7893 | NO |
