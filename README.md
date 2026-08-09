## Project overview

This repository is a research fork of **HoloSoma** focused on robust humanoid locomotion for the Unitree G1. The repository contains the modified HoloSoma framework, training and deployment utilities, experimental configurations, and analysis tools used throughout the project. The project aims to extend the original locomotion framework toward a perceptive locomotion in dynamic environments, with emphasis on detecting hazardous ground regions and preventing unstable foothold selection around moving obstacles.

**Event-Driven Ground Obstacle Avoidance for Humanoid Locomotion

Neuromorphic Control - Summer 2026 Project Report**

**
Team Members:**
- Protas, Maria.
- Ruiz, Ricardo.


**Course:** Neuromorphic ControlTerm: Summer 2026

**Institution:** University of Osnabrück

**Submission:** Final Project Report




#  I. Training guide

## 1. Activate the training environment

from the root folder of the project:

```bash
source scripts/source_mujoco_uv_setup.sh
```

For simplicity we should use a variable name for our training:

```bash
RUN_NAME="g1_original_rewards_80k"
```

The resulting directory will look similar to:

```text
logs/hv-g1-manager/20260809_123456-g1_original_rewards_80k-locomotion
```

Check CUDA:

```bash
python -c \
'import torch; print("torch =", torch.__version__); print("cuda =", torch.cuda.is_available())'
```

Expected:

```text
cuda = True
```

## 2. Confirm active rewards (and no other training or simulation is running)

Confirm rewards

```bash
scripts/confirm_rewards.py
```

For the original HoloSoma configuration, the important values should be:

```text
tracking_lin_vel_weight=2.0
left_hip_roll_pose_weight=1.0
right_hip_roll_pose_weight=1.0
```

Confirm no other training or simulation is running

```bash
pgrep -af '[t]rain_agent\.py|[r]un_sim\.py'
```

we should expect no outputs here.
## 3. Start fresh training

```bash
python src/holosoma/holosoma/train_agent.py \
  exp:g1-29dof-fast-sac \
  simulator:mjwarp \
  terrain:terrain-locomotion-plane \
  algo:fast-sac \
  --training.headless True \
  --training.num-envs 512 \
  --training.seed 42 \
  --training.name "$RUN_NAME" \
  --algo.config.num-learning-iterations 80000 \
  --algo.config.buffer-size 256 \
  --algo.config.batch-size 2048 \
  --algo.config.learning-starts 542 \
  --algo.config.policy-frequency 4 \
  --algo.config.num-updates 4 \
  --algo.config.actor-learning-rate 0.0003 \
  --algo.config.critic-learning-rate 0.0003 \
  --algo.config.alpha-learning-rate 0.0003 \
  --algo.config.compile False \
  --algo.config.amp True \
  --algo.config.amp-dtype bf16 \
  --algo.config.save-interval 5000 \
  --algo.config.logging-interval 10
```

The training values were chosen based on the profile of our training station. Training begins immediately. Because this command has no checkpoint, it is going to starts from zero. Because it has no reward CLI overrides, it uses the active source reward configuration printed by `scripts/confirm_rewards.py`.

With a 5k save interval, files should progressively save as:

```text
model_0005000.pt
model_0010000.pt
model_0015000.pt
...
model_0080000.pt
```




---




# II. Resuming from checkpoints

## 1. Select the latest checkpoint

```bash
SOURCE_RUN_NAME="g1_original_rewards_80k" (this is the name we had before)

SOURCE_RUN_DIR="$(
  ls -dt logs/hv-g1-manager/*"${SOURCE_RUN_NAME}"* |
  head -n 1
)"

echo "$SOURCE_RUN_DIR"

CKPT="$(ls -v "$SOURCE_RUN_DIR"/model_*.pt | tail -n 1)"
echo "$CKPT"
```

This is a simpler way for running from checkpoints

## 2. Resume checkpoint to the final target

Use the same settings as the original run, add the checkpoint, and choose a new name:

```bash
RESUME_NAME="resumed_g1_original_rewards_80k" (this is the resumes name)

python src/holosoma/holosoma/train_agent.py \
  exp:g1-29dof-fast-sac \
  simulator:mjwarp \
  terrain:terrain-locomotion-plane \
  algo:fast-sac \
  --training.headless True \
  --training.num-envs 512 \
  --training.seed 42 \
  --training.name "$NEW_RESUME_NAME" \                (new name)
  --training.checkpoint "$CKPT" \  (you can also use "/path/model_0050000.pt")
  --algo.config.num-learning-iterations 80000 \
  --algo.config.buffer-size 256 \
  --algo.config.batch-size 2048 \
  --algo.config.learning-starts 542 \
  --algo.config.policy-frequency 4 \
  --algo.config.num-updates 4 \
  --algo.config.actor-learning-rate 0.0003 \
  --algo.config.critic-learning-rate 0.0003 \
  --algo.config.alpha-learning-rate 0.0003 \
  --algo.config.compile False \
  --algo.config.amp True \
  --algo.config.amp-dtype bf16 \
  --algo.config.save-interval 5000 \
  --algo.config.logging-interval 10
```

`80000` is the final target. If the checkpoint is at 50k, the trainer continues toward 80k

# Additional practical tips for beginners

- Keep the PC connected to AC power :)
- Avoid running Classic MuJoCo or another training process simultaneously.
- Use unique, descriptive run names please.
- Preserve `holosoma_config.yaml`, the final PT, final ONNX, and `train.log` for every reportable run if you want to compare it.
- Do not edit reward or algorithm configuration while training is running.
- Check free disk space before a long run
- Avoid `kill -9`. If training must stop, use `Ctrl+C` in the actual training terminal and resume from the latest completed checkpoint.
- You can Monitor GPU usage:

```bash
nvidia-smi
```

- Confirm training is running:

```bash
pgrep -af '[t]rain_agent\.py'
```





---




# III. Deployment guide


## 1. Start MuJoCo from Terminal 1

Start the simulation
```bash
./scripts/start_simulation.sh
```

Alternatively, for deploying on a modified uneven terrain you an use

```bash
/start_simulation.sh uneven_test
```

Keep this terminal and the MuJoCo window open.


## 2. Select policies from Terminal 2

```bash
POLICY_1="/absolute/path/to/policy_1.pt"
POLICY_2="/absolute/path/to/policy_2.pt"
```

This set of commands if for systematization. However, you can always use: "logs/hv-g1-manager_g1_original_rewards_80kmodel_0080000.onnx". Each PT must have a same-name ONNX beside it:

```text
policy_1.pt
policy_1.onnx
policy_2.pt
policy_2.onnx
```

ONNX paths can also be supplied directly.


## 3. Deploy policies

```bash
./scripts/pt_deploy.sh "$POLICY_1" "$POLICY_2"
```

Policy 1 starts as the primary. Press `x` to switch.

## Controls

```text
]       Activate policy actions
o       Stop policy actions
i       Default pose
=       Toggle walking/standing
w / s   Forward/backward
a / d   Lateral movement
q / e   Rotation
z       Zero velocity
x       Switch policy 1 / policy 2
```

## Single-policy use

```bash
./scripts/pt_deploy.sh model.pt
```

With one supplied policy, `x` switches between that policy and HoloSoma’s bundled safety policy.

## MuJoCo window controls

These keys work when the MuJoCo window is focused:

```text
7           Decrease elastic-band length
8           Increase elastic-band length
9           Enable/disable elastic band
BACKSPACE   Reset simulation
```
## Safe shutdown

In the policy terminal:

```text
o (for stopping the policy)
Ctrl+C (in both terminals)
```

Do not rely on closing only the MuJoCo window as the policy process may continue running.

# Practical tips

- Prefer `.onnx` for deployment.
- The wrapper accepts `.pt` only when a same-name `.onnx` exists beside it.
- Start the simulator before starting the policy.
- Keep the policy terminal focused when using keyboard controls.
- Use `z` to zero velocity before stopping the controller.
- Use `o` if the robot behaves  weird unexpectedly.
- Avoid running multiple policy or simulator processes simultaneously.
- Runtime logs are stored under:

```text
logs/runtime/
```

- Check for remaining processes with:

```bash
pgrep -af '[r]un_policy\.py|[r]un_sim\.py'
```

- The policy wrapper uses the loopback interface `lo`, matching the validated local MuJoCo deployment workflow.
