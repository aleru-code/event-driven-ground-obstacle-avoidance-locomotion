# Policy to Classic MuJoCo execution-path audit

Static source inspection only; no policy or simulator was executed.

## Target files

- `src/holosoma/holosoma/run_sim.py` `bb665d4422582322594f1adbe87ca4447e47a234f6b0c959cb921809f282cc68`
- `src/holosoma/holosoma/eval_agent.py` `726700545b70fa0042f528fcb583726c4061153c54d6e90bcd30f05f944f28b7`
- `src/holosoma/holosoma/utils/inference_helpers.py` `8954b3e768193867a826bf70c99e2581b8c81bf6497bc9658be00f8074e46f29`
- `src/holosoma/holosoma/utils/sim_utils.py` `2acb829bc32452b29dda3698893f82e35a247b788556f0eb8dcd56971d3ff792`
- `src/holosoma/holosoma/envs/base_task/base_task.py` `f3e2d4b558341c4046d5ac6d09d8d65c3e60d33dcc43af4fa14d62ee0d71bbb9`
- `src/holosoma/holosoma/envs/locomotion/locomotion_manager.py` `130c745b420a7ff87519bd44961f07a6184bfd2633d092e50bc72ab1931357d3`
- `src/holosoma/holosoma/managers/action/manager.py` `b1b618b670477143713d7edc5cf6a6cb9565010a606f3d12b8fd8c8b00b4c9a6`
- `src/holosoma/holosoma/managers/action/terms/joint_control.py` `418c144bc01602a47f16511f4435032b7ac98ce0ec66653e010fdce3a32a6661`
- `src/holosoma/holosoma/agents/fast_sac/fast_sac_agent.py` `0beb99362b0cdc5247b43818dfe9518357d90758cfc39d4c72c95126b65038fc`
- `src/holosoma/holosoma/agents/fast_sac/fast_sac.py` `c0817d6256702bbc97668b6349c64dce6ef34558efe548877cec88593d776ea4`
- `src/holosoma/holosoma/simulator/mujoco/mujoco.py` `3a71bd7bff0d31dea8fcbfbba4cc426c9e8c161b875c4784d638fca92cae74e5`
- `src/holosoma/holosoma/simulator/mujoco/backends/classic_backend.py` `6560c92cd0aa697d495e22a173cd3da12977ee9adad5d9a7636b3b0cb76f0aa7`
- `src/holosoma_inference/holosoma_inference/run_policy.py` `0f9f9fda1f873f9d5fd91f801b09877a9579b92954650d599157e37fb187c5fb`
- `src/holosoma_inference/holosoma_inference/policies/base.py` `e47ddef3d0c12992135f35a5a6a90b3ed9d8d3eea07ff8ac71070367efdba9d6`
- `src/holosoma_inference/holosoma_inference/policies/locomotion.py` `c3e0997382ae57128a6da926be379736590ed489764fdf9251f3b601f8f7f243`

## Symbol call-site counts

| Symbol | Call/search sites |
|---|---:|
| `run_simulation` | 2 |
| `simulate_at_each_physics_step` | 8 |
| `process_actions` | 7 |
| `apply_actions` | 6 |
| `apply_torques_at_dof` | 7 |
| `policy_act` | 59 |
| `rl_inference` | 3 |
| `InferenceSession` | 2 |
| `eval_agent` | 3 |
