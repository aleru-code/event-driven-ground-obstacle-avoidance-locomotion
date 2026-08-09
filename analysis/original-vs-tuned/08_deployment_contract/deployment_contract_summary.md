# HoloSoma Classic MuJoCo deployment contract audit

This is a static source audit. No deployment was executed.

## Source artifacts

| File | SHA256 | Definitions | Signal groups |
|---|---|---:|---|
| `src/holosoma/holosoma/run_sim.py` | `bb665d4422582322594f1adbe87ca4447e47a234f6b0c959cb921809f282cc68` | 2 | launch_and_config, commands, action_flow |
| `src/holosoma/holosoma/config_types/run_sim.py` | `f9ceaca3a1662f5d4515413cef46eb30f381edb375923cd41a8b80e3fbcf327a` | 1 | launch_and_config, commands |
| `src/holosoma/holosoma/utils/sim_utils.py` | `2acb829bc32452b29dda3698893f82e35a247b788556f0eb8dcd56971d3ff792` | 11 | launch_and_config, action_flow, timing |
| `src/holosoma/holosoma/simulator/mujoco/mujoco.py` | `3a71bd7bff0d31dea8fcbfbba4cc426c9e8c161b875c4784d638fca92cae74e5` | 31 | launch_and_config, commands, base_state, joint_state, action_flow, feet_and_posture, timing, termination |
| `src/holosoma/holosoma/simulator/mujoco/backends/base.py` | `92f357399a634f0c24f103b6fa2557c906379ae643b5b43c6f4c186c6fa8a974` | 13 | launch_and_config, base_state, joint_state, action_flow, timing |
| `src/holosoma/holosoma/simulator/mujoco/backends/classic_backend.py` | `6560c92cd0aa697d495e22a173cd3da12977ee9adad5d9a7636b3b0cb76f0aa7` | 12 | launch_and_config, onnx_inference, base_state, joint_state, action_flow, timing |
| `src/holosoma/holosoma/simulator/mujoco/command_registry.py` | `7aa09fd6bd114865e0f804f9d45c26bc8b650878c4c7ad49155571206c7b2fab` | 5 | launch_and_config, onnx_inference, commands, action_flow |
| `src/holosoma_inference/holosoma_inference/run_policy.py` | `0f9f9fda1f873f9d5fd91f801b09877a9579b92954650d599157e37fb187c5fb` | 2 | launch_and_config, onnx_inference, commands, timing |
| `src/holosoma_inference/holosoma_inference/policies/base.py` | `e47ddef3d0c12992135f35a5a6a90b3ed9d8d3eea07ff8ac71070367efdba9d6` | 30 | launch_and_config, onnx_inference, commands, base_state, joint_state, action_flow, feet_and_posture, termination |
| `src/holosoma_inference/holosoma_inference/policies/locomotion.py` | `c3e0997382ae57128a6da926be379736590ed489764fdf9251f3b601f8f7f243` | 8 | launch_and_config, onnx_inference, commands, action_flow, feet_and_posture |
| `src/holosoma/holosoma/managers/observation/terms/locomotion.py` | `bfd989efb491eea89d72f9a366ce6cc23d9971e1e3d1273c11aff58eac12eb94` | 8 | launch_and_config, onnx_inference, commands, base_state, joint_state, action_flow |
| `src/holosoma/holosoma/managers/command/terms/locomotion.py` | `1e3bc98a206a3fe683b27f84f277adb13b32421d8f272bcf64f83924bd6e53c6` | 9 | launch_and_config, commands, action_flow, timing |
| `src/holosoma/holosoma/managers/action/terms/joint_control.py` | `418c144bc01602a47f16511f4435032b7ac98ce0ec66653e010fdce3a32a6661` | 14 | launch_and_config, onnx_inference, joint_state, action_flow, feet_and_posture, timing, termination |
| `src/holosoma/holosoma/managers/termination/terms/locomotion.py` | `4710779f7a63eaed5ff82c4fc52a04ade66bd37d15e9a725c232654e0aa1193f` | 3 | launch_and_config, onnx_inference, base_state, joint_state, action_flow, termination |
| `src/holosoma/holosoma/config_values/robot.py` | `abd81173051f6201bb09c368f05adb66811d555f67a543f59f60e1f8c64e292a` | 0 | launch_and_config, onnx_inference, joint_state, action_flow, feet_and_posture, termination |
| `src/holosoma_inference/holosoma_inference/config/config_values/robot.py` | `088680f54d3041ceb503f6da86a08b8209d0c82b8ab9464cb3e7e1368f9c0962` | 1 | launch_and_config, onnx_inference, joint_state, action_flow, feet_and_posture |
| `src/holosoma_inference/holosoma_inference/config/config_values/observation.py` | `02125536d12ebfb876b147e8a9aee24a42279c7b939dfdea869ea2b9d1c7d228` | 0 | launch_and_config, onnx_inference, commands, base_state, joint_state, feet_and_posture |

## High-value definitions

### `src/holosoma/holosoma/run_sim.py`

- line 22: `def run_simulation(config: RunSimConfig)`

### `src/holosoma/holosoma/config_types/run_sim.py`

- line 42: `class RunSimConfig`

### `src/holosoma/holosoma/utils/sim_utils.py`

- line 248: `def reset(self)`
- line 452: `def run(self)`
- line 537: `def _create_base_init_state(self)`
- line 553: `def _calculate_viewer_steps(self)`

### `src/holosoma/holosoma/simulator/mujoco/mujoco.py`

- line 453: `def _set_robot_joint_addressing(self)`
- line 506: `def _set_initial_joint_angles(self)`
- line 620: `def _set_robot_initial_state(self)`
- line 845: `def apply_torques_at_dof(self, torques: torch.Tensor)`
- line 892: `def simulate_at_each_physics_step(self)`
- line 909: `def get_actor_states_by_index(self, indices: ActorIndices)`
- line 979: `def set_actor_states_by_index(self, indices: ActorIndices, states: ActorStates, write_updates: bool=True)`
- line 1113: `def write_state_updates(self)`
- line 1123: `def set_actor_root_state_tensor(self, set_env_ids: torch.Tensor | None, root_states: torch.Tensor | None)`
- line 1144: `def set_dof_state_tensor(self, env_ids: EnvIds | None=None, dof_states: torch.Tensor | None=None)`
- line 1159: `def set_actor_root_state_tensor_robots(self, env_ids: EnvIds | None=None, root_states: torch.Tensor | None=None)`
- line 1205: `def set_dof_state_tensor_robots(self, env_ids: EnvIds | None=None, dof_states: torch.Tensor | None=None)`
- line 1246: `def get_dof_limits_properties(self)`
- line 1391: `def get_dof_forces(self, env_id: int=0)`
- line 1526: `def _zero_commands(self)`

### `src/holosoma/holosoma/simulator/mujoco/backends/base.py`

- line 52: `def step(self)`
- line 102: `def create_root_view(self, addrs: dict)`
- line 118: `def create_dof_pos_view(self, indices: slice, num_dof: int)`
- line 136: `def create_dof_vel_view(self, indices: slice, num_dof: int)`
- line 154: `def create_dof_acc_view(self, indices: slice, num_dof: int)`
- line 172: `def create_dof_state_view(self, dof_addrs: dict, num_dof: int)`
- line 226: `def set_root_state(self, env_ids: torch.Tensor, root_states: torch.Tensor, root_addrs: dict)`
- line 242: `def set_dof_state(self, env_ids: torch.Tensor, dof_states: torch.Tensor, dof_addrs: dict)`
- line 256: `def get_rigid_body_state_views(self)`

### `src/holosoma/holosoma/simulator/mujoco/backends/classic_backend.py`

- line 72: `def step(self)`
- line 143: `def create_root_view(self, addrs: dict)`
- line 169: `def create_dof_pos_view(self, indices: slice, num_dof: int)`
- line 188: `def create_dof_vel_view(self, indices: slice, num_dof: int)`
- line 207: `def create_dof_acc_view(self, indices: slice, num_dof: int)`
- line 241: `def create_dof_state_view(self, dof_addrs: dict, num_dof: int)`
- line 323: `def set_root_state(self, env_ids: torch.Tensor, root_states: torch.Tensor, root_addrs: dict)`
- line 373: `def set_dof_state(self, env_ids: torch.Tensor, dof_states: torch.Tensor, dof_addrs: dict)`

### `src/holosoma/holosoma/simulator/mujoco/command_registry.py`

- line 13: `class CommandRegistry`
- line 53: `def execute_command(self, keycode: int)`
- line 88: `def _adjust_command(self, index: int, delta: float)`
- line 92: `def _toggle_command(self, index: int)`
- line 96: `def _zero_commands(self)`

### `src/holosoma_inference/holosoma_inference/run_policy.py`

- line 101: `def run_policy(config: InferenceConfig)`

### `src/holosoma_inference/holosoma_inference/policies/base.py`

- line 35: `class BasePolicy`
- line 84: `def _setup_dof_mappings(self)`
- line 128: `def _initialize_history_state(self)`
- line 165: `def _init_policy_components(self, model_path, policy_action_scale, rl_rate)`
- line 216: `def _capture_policy_state(self)`
- line 227: `def _restore_policy_state(self, state: dict)`
- line 236: `def _activate_policy(self, index: int, announce: bool=True)`
- line 252: `def _on_policy_switched(self, model_path: str)`
- line 256: `def _init_command_components(self)`
- line 367: `def _setup_keyboard_listener(self)`
- line 387: `def setup_policy(self, model_path)`
- line 409: `def policy_act(obs_dict)`
- line 473: `def _print_observations(self, obs: dict[str, np.ndarray])`
- line 497: `def _print_joint_table(self, obs: dict[str, np.ndarray])`
- line 521: `def rl_inference(self, robot_state_data)`
- line 541: `def get_current_obs_buffer_dict(self, robot_state_data)`
- line 587: `def _prepare_group_observations(self, robot_state_data)`
- line 594: `def _update_obs_history(self, current_obs_dict: dict[str, dict[str, np.ndarray]])`
- line 639: `def get_init_target(self, robot_state_data)`
- line 649: `def policy_action(self)`
- line 718: `def _on_command_sent(self, cmd_q, robot_state_data)`
- line 725: `def _get_manual_command(self, robot_state_data)`
- line 729: `def _get_obs_phase_time(self)`
- line 736: `def update_phase_time(self)`
- line 745: `def _apply_velocity(self, vc: VelCmd)`
- line 758: `def _dispatch_command(self, cmd)`
- line 795: `def _handle_start_policy(self)`
- line 804: `def _handle_stop_policy(self)`
- line 812: `def _handle_init_state(self)`
- line 835: `def run(self)`

### `src/holosoma_inference/holosoma_inference/policies/locomotion.py`

- line 9: `class LocomotionPolicy`
- line 14: `def _apply_velocity(self, vc: VelCmd)`
- line 33: `def get_current_obs_buffer_dict(self, robot_state_data)`
- line 48: `def _get_obs_sin_phase(self)`
- line 52: `def _get_obs_cos_phase(self)`
- line 56: `def update_phase_time(self)`
- line 69: `def _dispatch_command(self, cmd)`
- line 84: `def _handle_stand_command(self)`

### `src/holosoma/holosoma/managers/observation/terms/locomotion.py`

- line 86: `def dof_pos(env: LeggedRobotLocomotionManager)`
- line 98: `def dof_vel(env: LeggedRobotLocomotionManager)`
- line 110: `def actions(env: LeggedRobotLocomotionManager)`
- line 122: `def command_lin_vel(env: LeggedRobotLocomotionManager)`
- line 134: `def command_ang_vel(env: LeggedRobotLocomotionManager)`

### `src/holosoma/holosoma/managers/command/terms/locomotion.py`

- line 12: `class LocomotionCommand`
- line 30: `def setup(self)`
- line 37: `def reset(self, env_ids: torch.Tensor | None)`
- line 47: `def step(self)`
- line 149: `def reset(self, env_ids: torch.Tensor | None)`
- line 152: `def step(self)`

### `src/holosoma/holosoma/managers/action/terms/joint_control.py`

- line 15: `class JointPositionActionTerm`
- line 78: `def setup(self)`
- line 106: `def action_dim(self)`
- line 110: `def process_actions(self, actions: torch.Tensor)`
- line 142: `def _apply_action_delay(self)`
- line 156: `def apply_actions(self)`
- line 170: `def _compute_torques(self, actions: torch.Tensor)`
- line 216: `def reset(self, env_ids: torch.Tensor | None=None)`
- line 254: `def update_pd_scales(self, env_ids: torch.Tensor, kp_values: torch.Tensor, kd_values: torch.Tensor)`
- line 259: `def update_rfi_scales(self, env_ids: torch.Tensor, rfi_values: torch.Tensor)`
- line 269: `def get_pd_scale_tensors(self)`
- line 273: `def get_rfi_scale_tensor(self)`
- line 277: `def get_prev_dof_vel(self)`
- line 326: `def _configure_action_scales(self, env: Any)`

### `src/holosoma/holosoma/managers/termination/terms/locomotion.py`

- line 50: `def dof_position_limit_exceeded(env, probability: float=1.0)`
- line 60: `def dof_velocity_limit_exceeded(env, probability: float=1.0)`

