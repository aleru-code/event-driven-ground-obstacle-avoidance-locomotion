# Classic MuJoCo deployment interface audit

## Ranked candidate source files

| Rank | Score | File |
|---:|---:|---|
| 1 | 782 | `/home/aleru/Projects/holosoma/src/holosoma/holosoma/simulator/mujoco/mujoco.py` |
| 2 | 596 | `/home/aleru/Projects/holosoma/src/holosoma_inference/holosoma_inference/inputs/tests/test_providers.py` |
| 3 | 430 | `/home/aleru/Projects/holosoma/src/holosoma/holosoma/config_values/robot.py` |
| 4 | 377 | `/home/aleru/Projects/holosoma/src/holosoma/holosoma/managers/command/terms/wbt.py` |
| 5 | 334 | `/home/aleru/Projects/holosoma/src/holosoma/holosoma/simulator/isaacsim/isaacsim.py` |
| 6 | 332 | `/home/aleru/Projects/holosoma/src/holosoma_inference/holosoma_inference/policies/base.py` |
| 7 | 329 | `/home/aleru/Projects/holosoma/src/holosoma/holosoma/simulator/mujoco/backends/warp_backend.py` |
| 8 | 300 | `/home/aleru/Projects/holosoma/src/holosoma/holosoma/simulator/mujoco/backends/classic_backend.py` |
| 9 | 284 | `/home/aleru/Projects/holosoma/src/holosoma/holosoma/simulator/mujoco/tensor_views.py` |
| 10 | 269 | `/home/aleru/Projects/holosoma/src/holosoma/holosoma/simulator/mujoco/mjw_views.py` |
| 11 | 265 | `/home/aleru/Projects/holosoma/src/holosoma_retargeting/holosoma_retargeting/src/interaction_mesh_retargeter.py` |
| 12 | 261 | `/home/aleru/Projects/holosoma/src/holosoma_inference/holosoma_inference/policies/wbt.py` |
| 13 | 257 | `/home/aleru/Projects/holosoma/src/holosoma/holosoma/simulator/isaacgym/isaacgym.py` |
| 14 | 192 | `/home/aleru/Projects/holosoma/src/holosoma/holosoma/envs/wbt/wbt_manager.py` |
| 15 | 186 | `/home/aleru/Projects/holosoma/src/holosoma/holosoma/managers/observation/terms/wbt.py` |
| 16 | 184 | `/home/aleru/Projects/holosoma/src/holosoma_retargeting/holosoma_retargeting/data_conversion/convert_data_format_mj.py` |
| 17 | 181 | `/home/aleru/Projects/holosoma/src/holosoma/holosoma/simulator/mujoco/scene_manager.py` |
| 18 | 173 | `/home/aleru/Projects/holosoma/src/holosoma/holosoma/simulator/mujoco/command_registry.py` |
| 19 | 170 | `/home/aleru/Projects/holosoma/src/holosoma_inference/holosoma_inference/run_policy.py` |
| 20 | 166 | `/home/aleru/Projects/holosoma/src/holosoma/holosoma/managers/command/manager.py` |
| 21 | 159 | `/home/aleru/Projects/holosoma/src/holosoma/holosoma/agents/modules/augmentation_utils.py` |
| 22 | 159 | `/home/aleru/Projects/holosoma/src/holosoma/holosoma/managers/action/terms/joint_control.py` |
| 23 | 149 | `/home/aleru/Projects/holosoma/src/holosoma/holosoma/utils/adapters/mujoco_draw_adapter.py` |
| 24 | 145 | `/home/aleru/Projects/holosoma/src/holosoma/holosoma/config_types/run_sim.py` |
| 25 | 145 | `/home/aleru/Projects/holosoma/src/holosoma/holosoma/run_sim.py` |
| 26 | 142 | `/home/aleru/Projects/holosoma/src/holosoma/holosoma/managers/reward/terms/locomotion.py` |
| 27 | 139 | `/home/aleru/Projects/holosoma/src/holosoma_inference/holosoma_inference/policies/locomotion.py` |
| 28 | 138 | `/home/aleru/Projects/holosoma/src/holosoma/holosoma/utils/rotations.py` |
| 29 | 133 | `/home/aleru/Projects/holosoma/src/holosoma/holosoma/simulator/mujoco/backends/base.py` |
| 30 | 132 | `/home/aleru/Projects/holosoma/src/holosoma_retargeting/holosoma_retargeting/evaluation/eval_retargeting.py` |

## CLI options

- `--topic` — `/home/aleru/Projects/holosoma/demo_scripts/ros2_velocity_publisher.py:115`
- `--hz` — `/home/aleru/Projects/holosoma/demo_scripts/ros2_velocity_publisher.py:127`
- `--num_envs` — `/home/aleru/Projects/holosoma/src/holosoma/holosoma/utils/sim_utils.py:74`
- `--seed` — `/home/aleru/Projects/holosoma/src/holosoma/holosoma/utils/sim_utils.py:75`
- `--env_spacing` — `/home/aleru/Projects/holosoma/src/holosoma/holosoma/utils/sim_utils.py:76`
- `--output_dir` — `/home/aleru/Projects/holosoma/src/holosoma/holosoma/utils/sim_utils.py:77`
- `--secondary` — `/home/aleru/Projects/holosoma/src/holosoma_inference/holosoma_inference/run_policy.py:181`
- `--topic` — `/home/aleru/Projects/holosoma/src/holosoma_inference/holosoma_inference_service/holosoma_service/scripts/publish_from_npz.py:117`
- `--rate` — `/home/aleru/Projects/holosoma/src/holosoma_inference/holosoma_inference_service/holosoma_service/scripts/publish_from_npz.py:118`
- `--loop` — `/home/aleru/Projects/holosoma/src/holosoma_inference/holosoma_inference_service/holosoma_service/scripts/publish_from_npz.py:119`
- `--ref-body` — `/home/aleru/Projects/holosoma/src/holosoma_inference/holosoma_inference_service/holosoma_service/scripts/publish_from_npz.py:120`
- `--secondary` — `/home/aleru/Projects/holosoma/src/holosoma_inference/holosoma_inference_service/holosoma_service/holosoma_service/policy_control/service_node.py:279`
- `--slack` — `/home/aleru/Projects/holosoma/tests/nightly/run_summary.py:227`

## Signal groups

### entrypoint

- `/home/aleru/Projects/holosoma/src/holosoma/holosoma/config_types/run_sim.py` (9 matches; run_sim)
- `/home/aleru/Projects/holosoma/src/holosoma_inference/holosoma_inference_service/holosoma_service/holosoma_service/policy_control/service_node.py` (9 matches; ArgumentParser, __main__, argparse, run_policy)
- `/home/aleru/Projects/holosoma/src/holosoma/holosoma/run_sim.py` (8 matches; __main__, run_sim)
- `/home/aleru/Projects/holosoma/src/holosoma_inference/holosoma_inference/run_policy.py` (8 matches; ArgumentParser, __main__, argparse, run_policy)
- `/home/aleru/Projects/holosoma/src/holosoma/holosoma/utils/sim_utils.py` (7 matches; ArgumentParser, argparse, run_sim)
- `/home/aleru/Projects/holosoma/tests/e2e/test_run_policy.py` (7 matches; run_policy)
- `/home/aleru/Projects/holosoma/demo_scripts/ros2_velocity_publisher.py` (3 matches; ArgumentParser, __main__, argparse)
- `/home/aleru/Projects/holosoma/src/holosoma_inference/holosoma_inference_service/holosoma_service/scripts/publish_from_npz.py` (3 matches; ArgumentParser, __main__, argparse)
- `/home/aleru/Projects/holosoma/src/holosoma_retargeting/holosoma_retargeting/data_conversion/convert_data_format_mj.py` (3 matches; __main__, run_sim)
- `/home/aleru/Projects/holosoma/tests/nightly/generate_report.py` (3 matches; ArgumentParser, __main__, argparse)
- `/home/aleru/Projects/holosoma/tests/nightly/run_summary.py` (3 matches; ArgumentParser, __main__, argparse)
- `/home/aleru/Projects/holosoma/scripts/confirm_rewards.py` (1 matches; __main__)
- `/home/aleru/Projects/holosoma/src/holosoma/holosoma/agents/modules/tests/test_augmentation_utils.py` (1 matches; __main__)
- `/home/aleru/Projects/holosoma/src/holosoma/holosoma/agents/modules/tests/test_module_dimensions.py` (1 matches; __main__)
- `/home/aleru/Projects/holosoma/src/holosoma/holosoma/config_types/robot.py` (1 matches; run_sim)

### mujoco

- `/home/aleru/Projects/holosoma/src/holosoma/holosoma/simulator/mujoco/mujoco.py` (185 matches; MjData, MjModel, mujoco, qpos, qvel)
- `/home/aleru/Projects/holosoma/src/holosoma/holosoma/simulator/mujoco/backends/warp_backend.py` (83 matches; MjData, MjModel, mujoco, qpos, qvel)
- `/home/aleru/Projects/holosoma/src/holosoma/holosoma/simulator/mujoco/backends/classic_backend.py` (78 matches; MjData, MjModel, mj_step, mujoco, qpos, qvel)
- `/home/aleru/Projects/holosoma/src/holosoma/holosoma/simulator/mujoco/tensor_views.py` (72 matches; MjData, mujoco, qpos, qvel)
- `/home/aleru/Projects/holosoma/src/holosoma/holosoma/simulator/mujoco/scene_manager.py` (57 matches; MjModel, mujoco)
- `/home/aleru/Projects/holosoma/src/holosoma/holosoma/simulator/mujoco/mjw_views.py` (54 matches; mujoco, qpos, qvel)
- `/home/aleru/Projects/holosoma/src/holosoma_retargeting/holosoma_retargeting/src/interaction_mesh_retargeter.py` (52 matches; MjData, MjModel, mujoco, qpos, qvel)
- `/home/aleru/Projects/holosoma/src/holosoma/holosoma/utils/adapters/mujoco_draw_adapter.py` (38 matches; mujoco)
- `/home/aleru/Projects/holosoma/src/holosoma/holosoma/simulator/mujoco/backends/base.py` (37 matches; MjData, MjModel, mj_step, mujoco, qpos, qvel)
- `/home/aleru/Projects/holosoma/src/holosoma_retargeting/holosoma_retargeting/data_conversion/convert_data_format_mj.py` (33 matches; MjData, MjModel, mujoco, qpos, qvel)
- `/home/aleru/Projects/holosoma/src/holosoma/holosoma/simulator/mujoco/video_recorder.py` (29 matches; mujoco)
- `/home/aleru/Projects/holosoma/src/holosoma/holosoma/simulator/mujoco/backends/warp_randomization.py` (28 matches; MjModel, mujoco)
- `/home/aleru/Projects/holosoma/src/holosoma_retargeting/holosoma_retargeting/evaluation/eval_retargeting.py` (28 matches; MjData, MjModel, mujoco, qpos)
- `/home/aleru/Projects/holosoma/src/holosoma_retargeting/holosoma_retargeting/examples/robot_retarget.py` (24 matches; mujoco, qpos)
- `/home/aleru/Projects/holosoma/src/holosoma/holosoma/config_types/simulator.py` (23 matches; mujoco)

### onnx

- `/home/aleru/Projects/holosoma/src/holosoma_inference/holosoma_inference/policies/base.py` (24 matches; .onnx, InferenceSession, onnxruntime, session.run)
- `/home/aleru/Projects/holosoma/src/holosoma_inference/holosoma_inference/config/tests/test_task_config.py` (14 matches; .onnx)
- `/home/aleru/Projects/holosoma/src/holosoma_inference/holosoma_inference/utils/tests/test_wandb.py` (13 matches; .onnx)
- `/home/aleru/Projects/holosoma/src/holosoma_inference/holosoma_inference/policies/wbt.py` (10 matches; .onnx, InferenceSession, onnxruntime, session.run)
- `/home/aleru/Projects/holosoma/src/holosoma/holosoma/agents/ppo/ppo.py` (5 matches; .onnx)
- `/home/aleru/Projects/holosoma/src/holosoma/holosoma/utils/inference_helpers.py` (4 matches; .onnx)
- `/home/aleru/Projects/holosoma/src/holosoma/holosoma/agents/fast_sac/fast_sac_agent.py` (3 matches; .onnx)
- `/home/aleru/Projects/holosoma/src/holosoma_inference/holosoma_inference/inputs/tests/test_providers.py` (3 matches; .onnx)
- `/home/aleru/Projects/holosoma/src/holosoma_inference/holosoma_inference/run_policy.py` (3 matches; .onnx)
- `/home/aleru/Projects/holosoma/src/holosoma_inference/holosoma_inference_service/holosoma_service/launch/teleop_with_holosoma_policy.launch.py` (2 matches; .onnx)
- `/home/aleru/Projects/holosoma/src/holosoma/holosoma/eval_agent.py` (1 matches; .onnx)
- `/home/aleru/Projects/holosoma/src/holosoma/tests/utils/test_file_cache.py` (1 matches; .onnx)
- `/home/aleru/Projects/holosoma/src/holosoma/tests/utils/test_onnx_export.py` (1 matches; .onnx)
- `/home/aleru/Projects/holosoma/src/holosoma_inference/holosoma_inference/config/config_values/task.py` (1 matches; .onnx)
- `/home/aleru/Projects/holosoma/src/holosoma_inference/holosoma_inference/inputs/tests/conftest.py` (1 matches; .onnx)

### command

- `/home/aleru/Projects/holosoma/src/holosoma_inference/holosoma_inference/inputs/tests/test_providers.py` (193 matches; command, commands)
- `/home/aleru/Projects/holosoma/src/holosoma/holosoma/simulator/isaacsim/isaacsim.py` (74 matches; command, commands)
- `/home/aleru/Projects/holosoma/src/holosoma_inference/holosoma_inference/policies/base.py` (60 matches; command, commands)
- `/home/aleru/Projects/holosoma/src/holosoma/holosoma/simulator/isaacgym/isaacgym.py` (56 matches; command, commands)
- `/home/aleru/Projects/holosoma/src/holosoma/holosoma/simulator/mujoco/command_registry.py` (53 matches; command, commands)
- `/home/aleru/Projects/holosoma/src/holosoma/holosoma/managers/command/manager.py` (49 matches; command, commands)
- `/home/aleru/Projects/holosoma/src/holosoma/holosoma/envs/wbt/wbt_manager.py` (46 matches; command)
- `/home/aleru/Projects/holosoma/src/holosoma/holosoma/managers/observation/terms/wbt.py` (45 matches; command)
- `/home/aleru/Projects/holosoma/src/holosoma_inference/holosoma_inference/policies/locomotion.py` (43 matches; command, commands, lin_vel_x, lin_vel_y)
- `/home/aleru/Projects/holosoma/src/holosoma/holosoma/managers/command/terms/locomotion.py` (36 matches; ang_vel_yaw, command, commands, lin_vel_x, lin_vel_y)
- `/home/aleru/Projects/holosoma/src/holosoma/holosoma/agents/modules/augmentation_utils.py` (35 matches; command, commands)
- `/home/aleru/Projects/holosoma/src/holosoma_inference/holosoma_inference/inputs/tests/test_joystick.py` (31 matches; command, commands)
- `/home/aleru/Projects/holosoma/src/holosoma/holosoma/managers/termination/terms/wbt.py` (29 matches; command)
- `/home/aleru/Projects/holosoma/src/holosoma_inference/holosoma_inference/inputs/impl/keyboard.py` (28 matches; command, commands)
- `/home/aleru/Projects/holosoma/src/holosoma_inference/holosoma_inference/policies/wbt.py` (27 matches; command, commands)

### base_velocity

- `/home/aleru/Projects/holosoma/src/holosoma/holosoma/managers/command/terms/wbt.py` (29 matches; root_ang_vel, root_lin_vel)
- `/home/aleru/Projects/holosoma/src/holosoma_inference/holosoma_inference/config/config_values/observation.py` (15 matches; base_ang_vel, base_lin_vel)
- `/home/aleru/Projects/holosoma/src/holosoma_retargeting/holosoma_retargeting/data_conversion/convert_data_format_mj.py` (13 matches; base_ang_vel, base_lin_vel)
- `/home/aleru/Projects/holosoma/src/holosoma/holosoma/simulator/isaacgym/urdf_scene_loader.py` (12 matches; angular_velocity, linear_velocity)
- `/home/aleru/Projects/holosoma/src/holosoma/holosoma/agents/modules/augmentation_utils.py` (11 matches; base_ang_vel, base_lin_vel)
- `/home/aleru/Projects/holosoma/src/holosoma/holosoma/simulator/isaacsim/usd_physics_utils.py` (10 matches; angular_velocity, linear_velocity)
- `/home/aleru/Projects/holosoma/src/holosoma/holosoma/simulator/isaacsim/isaacsim.py` (9 matches; angular_velocity, base_lin_vel, linear_velocity)
- `/home/aleru/Projects/holosoma/src/holosoma/holosoma/agents/modules/tests/test_augmentation_utils.py` (8 matches; base_ang_vel, base_lin_vel)
- `/home/aleru/Projects/holosoma/src/holosoma/holosoma/managers/observation/terms/locomotion.py` (8 matches; base_ang_vel, base_lin_vel)
- `/home/aleru/Projects/holosoma/src/holosoma/holosoma/managers/observation/terms/wbt.py` (8 matches; base_ang_vel, base_lin_vel)
- `/home/aleru/Projects/holosoma/src/holosoma/holosoma/config_values/loco/g1/observation.py` (6 matches; base_ang_vel, base_lin_vel)
- `/home/aleru/Projects/holosoma/src/holosoma/holosoma/config_values/loco/t1/observation.py` (6 matches; base_ang_vel, base_lin_vel)
- `/home/aleru/Projects/holosoma/src/holosoma/holosoma/config_values/wbt/g1/observation.py` (6 matches; base_ang_vel, base_lin_vel)
- `/home/aleru/Projects/holosoma/src/holosoma/holosoma/managers/reward/terms/locomotion.py` (5 matches; base_ang_vel, base_lin_vel)
- `/home/aleru/Projects/holosoma/src/holosoma/holosoma/simulator/isaacgym/isaacgym.py` (5 matches; angular_velocity, base_lin_vel, linear_velocity)

### orientation

- `/home/aleru/Projects/holosoma/src/holosoma/holosoma/config_values/robot.py` (330 matches; pitch, quat, roll)
- `/home/aleru/Projects/holosoma/src/holosoma/holosoma/utils/rotations.py` (138 matches; pitch, quat, quaternion, roll)
- `/home/aleru/Projects/holosoma/src/holosoma/holosoma/managers/command/terms/wbt.py` (95 matches; pitch, quat, quaternion, roll)
- `/home/aleru/Projects/holosoma/src/holosoma_inference/holosoma_inference/sdk/unitree_high_level/arm_client/const.py` (71 matches; pitch, roll)
- `/home/aleru/Projects/holosoma/src/holosoma/holosoma/utils/tests/test_rotations.py` (51 matches; quat, quaternion)
- `/home/aleru/Projects/holosoma/src/holosoma/tests/simulators/test_camera_controller.py` (51 matches; roll)
- `/home/aleru/Projects/holosoma/src/holosoma/holosoma/simulator/mujoco/mjw_views.py` (49 matches; quat, quaternion)
- `/home/aleru/Projects/holosoma/src/holosoma_inference/holosoma_inference/config/config_values/robot.py` (46 matches; pitch, roll)
- `/home/aleru/Projects/holosoma/src/holosoma_inference/holosoma_inference/policies/wbt.py` (39 matches; quat, quaternion)
- `/home/aleru/Projects/holosoma/src/holosoma_inference/holosoma_inference_service/holosoma_service/holosoma_service/retargetting/smpl_retargeter.py` (32 matches; quat, quaternion, roll)
- `/home/aleru/Projects/holosoma/src/holosoma_retargeting/holosoma_retargeting/config_types/data_type.py` (30 matches; pitch, roll)
- `/home/aleru/Projects/holosoma/src/holosoma_inference/holosoma_inference/sdk/unitree_high_level/arm_client/arm_client.py` (29 matches; pitch, quat, quaternion, roll)
- `/home/aleru/Projects/holosoma/src/holosoma/holosoma/managers/observation/terms/wbt.py` (28 matches; projected_gravity, quat, quaternion)
- `/home/aleru/Projects/holosoma/src/holosoma_inference/holosoma_inference/utils/math/quat.py` (28 matches; pitch, quat, quaternion, roll)
- `/home/aleru/Projects/holosoma/src/holosoma/holosoma/simulator/isaacsim/isaacsim.py` (27 matches; pitch, quat, quaternion, roll)

### joint_state

- `/home/aleru/Projects/holosoma/src/holosoma/holosoma/managers/command/terms/wbt.py` (85 matches; dof_pos, dof_vel, joint_pos, joint_vel)
- `/home/aleru/Projects/holosoma/src/holosoma/holosoma/simulator/mujoco/mujoco.py` (75 matches; dof_pos, dof_vel, qpos, qvel)
- `/home/aleru/Projects/holosoma/src/holosoma/holosoma/simulator/mujoco/mjw_views.py` (55 matches; dof_pos, dof_vel, qpos, qvel)
- `/home/aleru/Projects/holosoma/src/holosoma/holosoma/simulator/mujoco/backends/warp_backend.py` (49 matches; dof_pos, dof_vel, qpos, qvel)
- `/home/aleru/Projects/holosoma/src/holosoma/holosoma/simulator/mujoco/tensor_views.py` (40 matches; dof_pos, dof_vel, qpos, qvel)
- `/home/aleru/Projects/holosoma/src/holosoma_retargeting/holosoma_retargeting/data_conversion/convert_data_format_mj.py` (37 matches; dof_pos, dof_vel, joint_pos, joint_vel, qpos, qvel)
- `/home/aleru/Projects/holosoma/src/holosoma/holosoma/simulator/mujoco/backends/classic_backend.py` (35 matches; dof_pos, dof_vel, qpos, qvel)
- `/home/aleru/Projects/holosoma/src/holosoma/holosoma/simulator/isaacgym/isaacgym.py` (32 matches; dof_pos, dof_vel)
- `/home/aleru/Projects/holosoma/src/holosoma/holosoma/simulator/isaacsim/isaacsim.py` (32 matches; dof_pos, dof_vel, joint_pos, joint_vel)
- `/home/aleru/Projects/holosoma/src/holosoma/holosoma/managers/randomization/terms/locomotion.py` (24 matches; dof_pos, dof_vel, joint_pos, joint_vel)
- `/home/aleru/Projects/holosoma/src/holosoma_retargeting/holosoma_retargeting/src/interaction_mesh_retargeter.py` (22 matches; joint_pos, qpos, qvel)
- `/home/aleru/Projects/holosoma/src/holosoma_retargeting/holosoma_retargeting/data_conversion/viser_body_vel_player.py` (21 matches; joint_pos, joint_vel)
- `/home/aleru/Projects/holosoma/src/holosoma/holosoma/agents/callbacks/recording.py` (20 matches; dof_pos, dof_vel)
- `/home/aleru/Projects/holosoma/src/holosoma_inference/holosoma_inference/config/config_values/observation.py` (18 matches; dof_pos, dof_vel)
- `/home/aleru/Projects/holosoma/src/holosoma/holosoma/managers/action/terms/joint_control.py` (15 matches; dof_pos, dof_vel)

### action

- `/home/aleru/Projects/holosoma/src/holosoma/holosoma/managers/action/terms/joint_control.py` (124 matches; action, action_scale, actions, default_dof_pos, torque)
- `/home/aleru/Projects/holosoma/src/holosoma/holosoma/managers/action/manager.py` (81 matches; action, actions)
- `/home/aleru/Projects/holosoma/src/holosoma/holosoma/managers/action/base.py` (54 matches; action, actions, torque)
- `/home/aleru/Projects/holosoma/src/holosoma/holosoma/agents/fast_sac/fast_sac_agent.py` (52 matches; action, action_scale, actions)
- `/home/aleru/Projects/holosoma/src/holosoma/holosoma/agents/ppo/ppo.py` (52 matches; action, action_scale, actions)
- `/home/aleru/Projects/holosoma/src/holosoma_inference/holosoma_inference/policies/wbt.py` (50 matches; action, action_scale, actions)
- `/home/aleru/Projects/holosoma/src/holosoma_inference/holosoma_inference/policies/base.py` (46 matches; action, action_scale, actions)
- `/home/aleru/Projects/holosoma/src/holosoma/holosoma/managers/randomization/terms/locomotion.py` (43 matches; action, default_dof_pos, torque)
- `/home/aleru/Projects/holosoma/src/holosoma/holosoma/agents/fast_sac/fast_sac.py` (38 matches; action, action_scale, actions)
- `/home/aleru/Projects/holosoma/src/holosoma/holosoma/simulator/isaacgym/isaacgym.py` (35 matches; action, actions, torque)
- `/home/aleru/Projects/holosoma/src/holosoma/holosoma/agents/callbacks/recording.py` (30 matches; action, action_scale, actions, default_dof_pos, torque)
- `/home/aleru/Projects/holosoma/src/holosoma/holosoma/envs/base_task/base_task.py` (25 matches; action, actions, torque)
- `/home/aleru/Projects/holosoma/src/holosoma_retargeting/holosoma_retargeting/examples/robot_retarget.py` (24 matches; action)
- `/home/aleru/Projects/holosoma/src/holosoma/holosoma/simulator/mujoco/mujoco.py` (23 matches; torque)
- `/home/aleru/Projects/holosoma/src/holosoma/holosoma/agents/modules/augmentation_utils.py` (22 matches; action, actions, torque)

### feet

- `/home/aleru/Projects/holosoma/src/holosoma/holosoma/config_values/robot.py` (76 matches; ankle, feet, foot)
- `/home/aleru/Projects/holosoma/src/holosoma_retargeting/holosoma_retargeting/src/interaction_mesh_retargeter.py` (60 matches; body_pos, foot, xpos)
- `/home/aleru/Projects/holosoma/src/holosoma/holosoma/managers/reward/terms/locomotion.py` (49 matches; body_pos, feet, foot)
- `/home/aleru/Projects/holosoma/src/holosoma/holosoma/managers/command/terms/wbt.py` (42 matches; ankle, body_pos, foot)
- `/home/aleru/Projects/holosoma/src/holosoma_retargeting/holosoma_retargeting/config_types/data_type.py` (41 matches; ankle, foot)
- `/home/aleru/Projects/holosoma/src/holosoma/holosoma/managers/terrain/terms/locomotion.py` (29 matches; body_pos, feet, foot)
- `/home/aleru/Projects/holosoma/src/holosoma_retargeting/holosoma_retargeting/evaluation/eval_retargeting.py` (27 matches; ankle, foot, xpos)
- `/home/aleru/Projects/holosoma/src/holosoma_retargeting/holosoma_retargeting/config_types/robot.py` (26 matches; ankle, foot)
- `/home/aleru/Projects/holosoma/src/holosoma_inference/holosoma_inference_service/holosoma_service/holosoma_service/retargetting/smpl_retargeter.py` (23 matches; ankle, feet, foot, xpos)
- `/home/aleru/Projects/holosoma/src/holosoma/holosoma/utils/adapters/mujoco_draw_adapter.py` (18 matches; foot)
- `/home/aleru/Projects/holosoma/src/holosoma_retargeting/holosoma_retargeting/src/utils.py` (15 matches; body_pos, foot)
- `/home/aleru/Projects/holosoma/src/holosoma/holosoma/config_values/loco/g1/reward.py` (14 matches; feet)
- `/home/aleru/Projects/holosoma/src/holosoma/holosoma/config_values/loco/t1/reward.py` (14 matches; feet)
- `/home/aleru/Projects/holosoma/src/holosoma/holosoma/managers/termination/terms/wbt.py` (14 matches; body_pos)
- `/home/aleru/Projects/holosoma/src/holosoma/holosoma/utils/adapters/isaacgym_draw_adapter.py` (13 matches; foot)

### termination

- `/home/aleru/Projects/holosoma/src/holosoma/holosoma/envs/base_task/base_task.py` (66 matches; reset, termination)
- `/home/aleru/Projects/holosoma/src/holosoma/holosoma/managers/termination/manager.py` (37 matches; reset, terminate, termination)
- `/home/aleru/Projects/holosoma/src/holosoma/tests/simulators/isaacsim/test_state_accessors.py` (31 matches; reset)
- `/home/aleru/Projects/holosoma/src/holosoma/holosoma/envs/locomotion/locomotion_manager.py` (28 matches; done, reset, terminate, termination)
- `/home/aleru/Projects/holosoma/src/holosoma_inference/holosoma_inference/policies/tests/test_wbt_utils.py` (28 matches; reset)
- `/home/aleru/Projects/holosoma/src/holosoma/holosoma/agents/fast_sac/fast_sac_utils.py` (26 matches; done)
- `/home/aleru/Projects/holosoma/src/holosoma/holosoma/agents/ppo/ppo.py` (25 matches; done, reset)
- `/home/aleru/Projects/holosoma/src/holosoma/holosoma/managers/reset_events/manager.py` (23 matches; reset)
- `/home/aleru/Projects/holosoma/src/holosoma/holosoma/managers/randomization/manager.py` (20 matches; reset)
- `/home/aleru/Projects/holosoma/src/holosoma/holosoma/managers/curriculum/manager.py` (19 matches; reset)
- `/home/aleru/Projects/holosoma/src/holosoma/holosoma/managers/termination/terms/locomotion.py` (19 matches; terminate, termination)
- `/home/aleru/Projects/holosoma/src/holosoma/holosoma/managers/termination/terms/wbt.py` (19 matches; reset, terminate, termination)
- `/home/aleru/Projects/holosoma/src/holosoma/holosoma/agents/fast_sac/fast_sac_agent.py` (18 matches; done, reset)
- `/home/aleru/Projects/holosoma/src/holosoma/holosoma/simulator/base_simulator/base_simulator.py` (18 matches; reset)
- `/home/aleru/Projects/holosoma/src/holosoma/holosoma/managers/command/manager.py` (17 matches; reset)

### timing

- `/home/aleru/Projects/holosoma/src/holosoma/holosoma/managers/command/terms/wbt.py` (74 matches; time_step, timestep)
- `/home/aleru/Projects/holosoma/src/holosoma_inference/holosoma_inference/policies/tests/test_wbt_utils.py` (64 matches; timestep)
- `/home/aleru/Projects/holosoma/src/holosoma_inference/holosoma_inference/policies/wbt.py` (34 matches; time_step, timestep)
- `/home/aleru/Projects/holosoma/src/holosoma_inference/holosoma_inference/utils/rate.py` (31 matches; sleep)
- `/home/aleru/Projects/holosoma/src/holosoma_inference/holosoma_inference/policies/wbt_utils.py` (20 matches; timestep)
- `/home/aleru/Projects/holosoma/src/holosoma/holosoma/utils/rate.py` (18 matches; self.dt, sleep)
- `/home/aleru/Projects/holosoma/src/holosoma/holosoma/simulator/shared/video_recorder.py` (10 matches; control_decimation, decimation)
- `/home/aleru/Projects/holosoma/src/holosoma/holosoma/utils/inference_helpers.py` (10 matches; time_step)
- `/home/aleru/Projects/holosoma/src/holosoma/holosoma/simulator/isaacsim/isaacsim.py` (8 matches; control_decimation, decimation)
- `/home/aleru/Projects/holosoma/src/holosoma_inference/holosoma_inference/utils/tests/test_latency.py` (8 matches; sleep)
- `/home/aleru/Projects/holosoma/src/holosoma_inference/holosoma_inference/sdk/unitree_high_level/arm_client/arm_client.py` (7 matches; control_dt, sleep)
- `/home/aleru/Projects/holosoma/src/holosoma/holosoma/config_types/command.py` (6 matches; timestep)
- `/home/aleru/Projects/holosoma/src/holosoma/holosoma/agents/callbacks/recording.py` (5 matches; control_decimation, decimation)
- `/home/aleru/Projects/holosoma/src/holosoma/holosoma/agents/modules/logging_utils.py` (5 matches; timestep)
- `/home/aleru/Projects/holosoma/src/holosoma/holosoma/managers/action/terms/joint_control.py` (5 matches; control_decimation, decimation)

