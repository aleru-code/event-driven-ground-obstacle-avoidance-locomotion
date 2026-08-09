# Reward component scaling verification

Common Episode/Raw/weight factor: `0.0199999985435`

Population SD across terms: `5.59737340506e-08`

Range: `[0.0199998123612, 0.0199999997135]`

| Metric | Weight | Episode/Raw | Ratio/weight | Consistent |
|---|---:|---:|---:|:---:|
| `tracking_lin_vel` | 2 | 0.0399999989 | 0.0199999994 | YES |
| `tracking_ang_vel` | 1.5 | 0.0299999996 | 0.0199999997 | YES |
| `penalty_ang_vel_xy` | -1 | -0.0199999985 | 0.0199999985 | YES |
| `penalty_orientation` | -10 | -0.199999985 | 0.0199999985 | YES |
| `penalty_action_rate` | -2 | -0.039999997 | 0.0199999985 | YES |
| `feet_phase` | 5 | 0.0999999977 | 0.0199999995 | YES |
| `pose` | -0.5 | -0.00999999926 | 0.0199999985 | YES |
| `penalty_close_feet_xy` | -10 | -0.199999991 | 0.0199999991 | YES |
| `penalty_feet_ori` | -5 | -0.0999999928 | 0.0199999986 | YES |
| `alive` | 10 | 0.199998124 | 0.0199998124 | YES |
