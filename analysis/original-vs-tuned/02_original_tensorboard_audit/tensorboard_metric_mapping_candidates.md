# TensorBoard metric mapping audit

- Event file: `/home/aleru/Projects/holosoma/logs/hv-g1-manager/20260809_155747-original_holosoma_80k-locomotion/events.out.tfevents.1786291069.aleru-Predator-PHN16-71.1482357.0`
- SHA256: `9b402fa418333ca04587ac4284605aaeeedb4e6a6390ad798e8f4f5212717ead`
- Scalar tags: 43
- Tensor tags: 0

## Scalar tag coverage

| Tag | Count | First | Last | Mode Δstep | Mode fraction |
|---|---:|---:|---:|---:|---:|
| `Env/action_clip_frac` | 7946 | 550 | 80000 | 10 | 1.000 |
| `Env/average_episode_length` | 7946 | 550 | 80000 | 10 | 1.000 |
| `Env/penalty_scale` | 7946 | 550 | 80000 | 10 | 1.000 |
| `Episode/rew_alive` | 7893 | 550 | 80000 | 10 | 0.993 |
| `Episode/rew_feet_phase` | 7893 | 550 | 80000 | 10 | 0.993 |
| `Episode/rew_penalty_action_rate` | 7893 | 550 | 80000 | 10 | 0.993 |
| `Episode/rew_penalty_ang_vel_xy` | 7893 | 550 | 80000 | 10 | 0.993 |
| `Episode/rew_penalty_close_feet_xy` | 7893 | 550 | 80000 | 10 | 0.993 |
| `Episode/rew_penalty_feet_ori` | 7893 | 550 | 80000 | 10 | 0.993 |
| `Episode/rew_penalty_orientation` | 7893 | 550 | 80000 | 10 | 0.993 |
| `Episode/rew_pose` | 7893 | 550 | 80000 | 10 | 0.993 |
| `Episode/rew_tracking_ang_vel` | 7893 | 550 | 80000 | 10 | 0.993 |
| `Episode/rew_tracking_lin_vel` | 7893 | 550 | 80000 | 10 | 0.993 |
| `Loss/action_std` | 7946 | 550 | 80000 | 10 | 1.000 |
| `Loss/actor_grad_norm` | 7946 | 550 | 80000 | 10 | 1.000 |
| `Loss/actor_loss` | 7946 | 550 | 80000 | 10 | 1.000 |
| `Loss/alpha_loss` | 7946 | 550 | 80000 | 10 | 1.000 |
| `Loss/alpha_value` | 7946 | 550 | 80000 | 10 | 1.000 |
| `Loss/buffer_rewards` | 7946 | 550 | 80000 | 10 | 1.000 |
| `Loss/critic_grad_norm` | 7946 | 550 | 80000 | 10 | 1.000 |
| `Loss/env_rewards` | 7946 | 550 | 80000 | 10 | 1.000 |
| `Loss/policy_entropy` | 7946 | 550 | 80000 | 10 | 1.000 |
| `Loss/qf_loss` | 7946 | 550 | 80000 | 10 | 1.000 |
| `Loss/qf_max` | 7946 | 550 | 80000 | 10 | 1.000 |
| `Loss/qf_min` | 7946 | 550 | 80000 | 10 | 1.000 |
| `Perf/collection_time` | 7946 | 550 | 80000 | 10 | 1.000 |
| `Perf/learning_time` | 7946 | 550 | 80000 | 10 | 1.000 |
| `Perf/total_fps` | 7946 | 550 | 80000 | 10 | 1.000 |
| `RawEpisode/raw_rew_alive` | 7893 | 550 | 80000 | 10 | 0.993 |
| `RawEpisode/raw_rew_feet_phase` | 7893 | 550 | 80000 | 10 | 0.993 |
| `RawEpisode/raw_rew_penalty_action_rate` | 7893 | 550 | 80000 | 10 | 0.993 |
| `RawEpisode/raw_rew_penalty_ang_vel_xy` | 7893 | 550 | 80000 | 10 | 0.993 |
| `RawEpisode/raw_rew_penalty_close_feet_xy` | 7893 | 550 | 80000 | 10 | 0.993 |
| `RawEpisode/raw_rew_penalty_feet_ori` | 7893 | 550 | 80000 | 10 | 0.993 |
| `RawEpisode/raw_rew_penalty_orientation` | 7893 | 550 | 80000 | 10 | 0.993 |
| `RawEpisode/raw_rew_pose` | 7893 | 550 | 80000 | 10 | 0.993 |
| `RawEpisode/raw_rew_tracking_ang_vel` | 7893 | 550 | 80000 | 10 | 0.993 |
| `RawEpisode/raw_rew_tracking_lin_vel` | 7893 | 550 | 80000 | 10 | 0.993 |
| `Train/mean_episode_length` | 7946 | 550 | 80000 | 10 | 1.000 |
| `Train/mean_episode_length/time` | 7946 | 550 | 80000 | 10 | 1.000 |
| `Train/mean_reward` | 7946 | 550 | 80000 | 10 | 1.000 |
| `Train/mean_reward/time` | 7946 | 550 | 80000 | 10 | 1.000 |
| `Train/num_samples` | 7946 | 550 | 80000 | 10 | 1.000 |

## Expected metric mapping candidates

### `mean_reward`

| Candidate tag | Match score |
|---|---:|
| `Train/mean_reward` | 90 |
| `Train/mean_reward/time` | 75 |
| `Loss/buffer_rewards` | 25 |
| `Loss/env_rewards` | 25 |
| `Train/mean_episode_length` | 25 |
| `Train/mean_episode_length/time` | 25 |

### `mean_episode_length`

| Candidate tag | Match score |
|---|---:|
| `Train/mean_episode_length` | 90 |
| `Train/mean_episode_length/time` | 75 |
| `Env/average_episode_length` | 33 |
| `Episode/rew_alive` | 16 |
| `Episode/rew_feet_phase` | 16 |
| `Episode/rew_penalty_action_rate` | 16 |
| `Episode/rew_penalty_ang_vel_xy` | 16 |
| `Episode/rew_penalty_close_feet_xy` | 16 |

### `env_average_episode_length`

| Candidate tag | Match score |
|---|---:|
| `Env/average_episode_length` | 100 |
| `Train/mean_episode_length` | 33 |
| `Train/mean_episode_length/time` | 33 |
| `Episode/rew_alive` | 16 |
| `Episode/rew_feet_phase` | 16 |
| `Episode/rew_penalty_action_rate` | 16 |
| `Episode/rew_penalty_ang_vel_xy` | 16 |
| `Episode/rew_penalty_close_feet_xy` | 16 |

### `tracking_lin_vel`

| Candidate tag | Match score |
|---|---:|
| `Episode/rew_tracking_lin_vel` | 90 |
| `RawEpisode/raw_rew_tracking_lin_vel` | 90 |
| `Episode/rew_tracking_ang_vel` | 37 |
| `RawEpisode/raw_rew_tracking_ang_vel` | 37 |
| `Episode/rew_penalty_ang_vel_xy` | 25 |
| `RawEpisode/raw_rew_penalty_ang_vel_xy` | 25 |
| `Episode/rew_alive` | 12 |
| `Episode/rew_feet_phase` | 12 |

### `tracking_ang_vel`

| Candidate tag | Match score |
|---|---:|
| `Episode/rew_tracking_ang_vel` | 90 |
| `RawEpisode/raw_rew_tracking_ang_vel` | 90 |
| `Episode/rew_penalty_ang_vel_xy` | 37 |
| `Episode/rew_tracking_lin_vel` | 37 |
| `RawEpisode/raw_rew_penalty_ang_vel_xy` | 37 |
| `RawEpisode/raw_rew_tracking_lin_vel` | 37 |
| `Episode/rew_alive` | 12 |
| `Episode/rew_feet_phase` | 12 |

### `penalty_ang_vel_xy`

| Candidate tag | Match score |
|---|---:|
| `Episode/rew_penalty_ang_vel_xy` | 90 |
| `RawEpisode/raw_rew_penalty_ang_vel_xy` | 90 |
| `Episode/rew_tracking_ang_vel` | 37 |
| `RawEpisode/raw_rew_tracking_ang_vel` | 37 |
| `Episode/rew_penalty_action_rate` | 25 |
| `Episode/rew_penalty_close_feet_xy` | 25 |
| `Episode/rew_penalty_feet_ori` | 25 |
| `Episode/rew_penalty_orientation` | 25 |

### `penalty_orientation`

| Candidate tag | Match score |
|---|---:|
| `Episode/rew_penalty_orientation` | 90 |
| `RawEpisode/raw_rew_penalty_orientation` | 90 |
| `Episode/rew_penalty_action_rate` | 33 |
| `Episode/rew_penalty_ang_vel_xy` | 33 |
| `Episode/rew_penalty_close_feet_xy` | 33 |
| `Episode/rew_penalty_feet_ori` | 33 |
| `RawEpisode/raw_rew_penalty_action_rate` | 33 |
| `RawEpisode/raw_rew_penalty_ang_vel_xy` | 33 |

### `penalty_action_rate`

| Candidate tag | Match score |
|---|---:|
| `Episode/rew_penalty_action_rate` | 90 |
| `RawEpisode/raw_rew_penalty_action_rate` | 90 |
| `Episode/rew_penalty_ang_vel_xy` | 25 |
| `Episode/rew_penalty_close_feet_xy` | 25 |
| `Episode/rew_penalty_feet_ori` | 25 |
| `Episode/rew_penalty_orientation` | 25 |
| `RawEpisode/raw_rew_penalty_ang_vel_xy` | 25 |
| `RawEpisode/raw_rew_penalty_close_feet_xy` | 25 |

### `feet_phase`

| Candidate tag | Match score |
|---|---:|
| `Episode/rew_feet_phase` | 90 |
| `RawEpisode/raw_rew_feet_phase` | 90 |
| `Episode/rew_penalty_close_feet_xy` | 33 |
| `Episode/rew_penalty_feet_ori` | 33 |
| `RawEpisode/raw_rew_penalty_close_feet_xy` | 33 |
| `RawEpisode/raw_rew_penalty_feet_ori` | 33 |
| `Episode/rew_alive` | 16 |
| `Episode/rew_penalty_action_rate` | 16 |

### `pose`

| Candidate tag | Match score |
|---|---:|
| `Episode/rew_pose` | 90 |
| `RawEpisode/raw_rew_pose` | 90 |
| `Episode/rew_alive` | 25 |
| `Episode/rew_feet_phase` | 25 |
| `Episode/rew_penalty_action_rate` | 25 |
| `Episode/rew_penalty_ang_vel_xy` | 25 |
| `Episode/rew_penalty_close_feet_xy` | 25 |
| `Episode/rew_penalty_feet_ori` | 25 |

### `penalty_close_feet_xy`

| Candidate tag | Match score |
|---|---:|
| `Episode/rew_penalty_close_feet_xy` | 90 |
| `RawEpisode/raw_rew_penalty_close_feet_xy` | 90 |
| `Episode/rew_penalty_feet_ori` | 37 |
| `RawEpisode/raw_rew_penalty_feet_ori` | 37 |
| `Episode/rew_feet_phase` | 25 |
| `Episode/rew_penalty_action_rate` | 25 |
| `Episode/rew_penalty_ang_vel_xy` | 25 |
| `Episode/rew_penalty_orientation` | 25 |

### `penalty_feet_ori`

| Candidate tag | Match score |
|---|---:|
| `Episode/rew_penalty_feet_ori` | 90 |
| `RawEpisode/raw_rew_penalty_feet_ori` | 90 |
| `Episode/rew_penalty_close_feet_xy` | 37 |
| `Episode/rew_penalty_orientation` | 37 |
| `RawEpisode/raw_rew_penalty_close_feet_xy` | 37 |
| `RawEpisode/raw_rew_penalty_orientation` | 37 |
| `Episode/rew_feet_phase` | 25 |
| `Episode/rew_penalty_action_rate` | 25 |

### `alive`

| Candidate tag | Match score |
|---|---:|
| `Episode/rew_alive` | 90 |
| `RawEpisode/raw_rew_alive` | 90 |
| `Episode/rew_feet_phase` | 25 |
| `Episode/rew_penalty_action_rate` | 25 |
| `Episode/rew_penalty_ang_vel_xy` | 25 |
| `Episode/rew_penalty_close_feet_xy` | 25 |
| `Episode/rew_penalty_feet_ori` | 25 |
| `Episode/rew_penalty_orientation` | 25 |

### `actor_loss`

| Candidate tag | Match score |
|---|---:|
| `Loss/actor_loss` | 90 |
| `Loss/actor_grad_norm` | 50 |
| `Loss/action_std` | 25 |
| `Loss/alpha_loss` | 25 |
| `Loss/alpha_value` | 25 |
| `Loss/buffer_rewards` | 25 |
| `Loss/critic_grad_norm` | 25 |
| `Loss/env_rewards` | 25 |

### `qf_loss`

| Candidate tag | Match score |
|---|---:|
| `Loss/qf_loss` | 90 |
| `Loss/action_std` | 50 |
| `Loss/actor_grad_norm` | 50 |
| `Loss/actor_loss` | 50 |
| `Loss/alpha_loss` | 50 |
| `Loss/alpha_value` | 50 |
| `Loss/buffer_rewards` | 50 |
| `Loss/critic_grad_norm` | 50 |

### `qf_max`

| Candidate tag | Match score |
|---|---:|
| `Loss/qf_max` | 90 |

### `qf_min`

| Candidate tag | Match score |
|---|---:|
| `Loss/qf_min` | 90 |

### `alpha_loss`

| Candidate tag | Match score |
|---|---:|
| `Loss/alpha_loss` | 90 |
| `Loss/alpha_value` | 50 |
| `Loss/action_std` | 25 |
| `Loss/actor_grad_norm` | 25 |
| `Loss/actor_loss` | 25 |
| `Loss/buffer_rewards` | 25 |
| `Loss/critic_grad_norm` | 25 |
| `Loss/env_rewards` | 25 |

### `alpha_value`

| Candidate tag | Match score |
|---|---:|
| `Loss/alpha_value` | 90 |
| `Loss/alpha_loss` | 75 |

### `policy_entropy`

| Candidate tag | Match score |
|---|---:|
| `Loss/policy_entropy` | 90 |

### `action_std`

| Candidate tag | Match score |
|---|---:|
| `Loss/action_std` | 90 |
| `Env/action_clip_frac` | 25 |
| `Episode/rew_penalty_action_rate` | 25 |
| `RawEpisode/raw_rew_penalty_action_rate` | 25 |

### `env_rewards`

| Candidate tag | Match score |
|---|---:|
| `Loss/env_rewards` | 90 |
| `Env/action_clip_frac` | 25 |
| `Env/average_episode_length` | 25 |
| `Env/penalty_scale` | 25 |
| `Loss/buffer_rewards` | 25 |

### `action_clip_frac`

| Candidate tag | Match score |
|---|---:|
| `Env/action_clip_frac` | 90 |
| `Episode/rew_penalty_action_rate` | 16 |
| `Loss/action_std` | 16 |
| `RawEpisode/raw_rew_penalty_action_rate` | 16 |

