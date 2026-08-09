# Original vs tuned checkpoint/config audit

- Original PT SHA256: `b637b55c0a2113a63f0b25d3444a2e89e464cb9cb00e596f94ef019ce5896afa`
- Tuned PT SHA256: `6256ed3d1ee14b4798cab404a7305bd7bfa2b2e234feec6981c3abf8c3b17071`
- Original ONNX SHA256: `ac287492e4ab60d89e6212e9a2083bea6b135d30d2197fe2fb34090668a417ba`
- Tuned ONNX SHA256: `9b81c76a917025724e04fc36c47c8942776a5816ef4f900e0d4466100095d9aa`

| Parameter | Original | Tuned | Same |
|---|---|---|:---:|
| `reward.terms.pose.params.pose_weights[1]` | `1.0` | `1.5` | NO |
| `reward.terms.pose.params.pose_weights[7]` | `1.0` | `1.5` | NO |
| `reward.terms.tracking_lin_vel.weight` | `2.0` | `2.2` | NO |
| `training.checkpoint` | `None` | `/home/aleru/Projects/holosoma/logs/hv-g1-manager/20260808_192339-g1_29dof_fast_sac_tuned_v1_50k_resume30k-locomotion/model_0050000.pt` | NO |
| `training.name` | `original_holosoma_80k` | `g1_29dof_fast_sac_tuned_v1_80k_resume50k` | NO |
