#!/usr/bin/env python3

from __future__ import annotations

import argparse
import copy
import csv
import dataclasses
import hashlib
import json
import math
import traceback
import types
from pathlib import Path

import numpy as np
import torch



def file_sha256(path):
    digest = hashlib.sha256()

    with Path(path).open("rb") as stream:
        for block in iter(
            lambda: stream.read(
                1024 * 1024
            ),
            b"",
        ):
            digest.update(
                block
            )

    return digest.hexdigest()


def to_numpy(value):
    if value is None:
        return None

    # Classic MuJoCo exposes state through tensor proxy objects. Their
    # supported materialization interface is indexing, not np.asarray().
    if getattr(value, "_is_tensor_proxy", False):
        value = value[:]

    if torch.is_tensor(value):
        return (
            value
            .detach()
            .cpu()
            .numpy()
        )

    try:
        return np.asarray(value)
    except Exception:
        return None


def set_attr_force(obj, name, value):
    try:
        object.__setattr__(
            obj,
            name,
            value,
        )
        return True
    except Exception:
        try:
            setattr(
                obj,
                name,
                value,
            )
            return True
        except Exception:
            return False


def patch_config(config, steps, seed):
    """
    Convert the embedded training configuration into a deterministic
    single-environment Classic MuJoCo evaluation configuration.

    Only deployment/runtime fields are changed.
    Reward configuration is untouched.
    """

    try:
        from holosoma.config_types.simulator import (
            MujocoBackend,
        )

        classic_backend = getattr(
            MujocoBackend,
            "CLASSIC",
            None,
        )

    except Exception:
        classic_backend = None

    changes = []

    seen = set()

    def recurse(obj, path="root"):

        if obj is None:
            return

        if isinstance(
            obj,
            (
                str,
                bytes,
                int,
                float,
                bool,
                np.ndarray,
                torch.Tensor,
            ),
        ):
            return

        obj_id = id(obj)

        if obj_id in seen:
            return

        seen.add(obj_id)

        # dictionaries
        if isinstance(obj, dict):

            for key in list(
                obj.keys()
            ):

                value = obj[key]

                key_l = str(
                    key
                ).lower()

                new_value = None

                if key_l == "num_envs":
                    new_value = 1

                elif key_l == "seed":
                    new_value = seed

                elif key_l in {
                    "device",
                    "sim_device",
                    "rl_device",
                }:
                    new_value = "cpu"

                elif key_l == "headless":
                    new_value = True

                elif key_l == "max_eval_steps":
                    new_value = steps

                elif key_l == "export_onnx":
                    new_value = False

                elif (
                    key_l
                    == "mujoco_backend"
                    and classic_backend
                    is not None
                ):
                    new_value = (
                        classic_backend
                    )

                if new_value is not None:

                    old = obj[key]

                    obj[key] = (
                        new_value
                    )

                    changes.append({
                        "path":
                            f"{path}.{key}",

                        "old":
                            repr(old),

                        "new":
                            repr(
                                new_value
                            ),
                    })

                recurse(
                    obj[key],
                    f"{path}.{key}",
                )

            return

        # sequences
        if isinstance(
            obj,
            (list, tuple),
        ):

            for index, item in enumerate(
                obj
            ):
                recurse(
                    item,
                    f"{path}[{index}]",
                )

            return

        try:
            attrs = vars(obj)
        except Exception:
            return

        for name in list(
            attrs.keys()
        ):

            if name.startswith("_"):
                continue

            try:
                value = getattr(
                    obj,
                    name,
                )
            except Exception:
                continue

            name_l = (
                name.lower()
            )

            new_value = None

            if name_l == "num_envs":
                new_value = 1

            elif name_l == "seed":
                new_value = seed

            elif name_l in {
                "device",
                "sim_device",
                "rl_device",
            }:
                new_value = "cpu"

            elif name_l == "headless":
                new_value = True

            elif name_l == "max_eval_steps":
                new_value = steps

            elif name_l == "export_onnx":
                new_value = False

            elif (
                name_l
                == "mujoco_backend"
                and classic_backend
                is not None
            ):
                new_value = (
                    classic_backend
                )

            if new_value is not None:

                old = value

                if set_attr_force(
                    obj,
                    name,
                    new_value,
                ):
                    value = (
                        new_value
                    )

                    changes.append({
                        "path":
                            f"{path}.{name}",

                        "old":
                            repr(old),

                        "new":
                            repr(
                                new_value
                            ),
                    })

            recurse(
                value,
                f"{path}.{name}",
            )

    recurse(config)

    # Explicit root device, if available.
    if hasattr(
        config,
        "device",
    ):
        old = config.device

        if set_attr_force(
            config,
            "device",
            "cpu",
        ):
            changes.append({
                "path":
                    "root.device",

                "old":
                    repr(old),

                "new":
                    "'cpu'",
            })

    # Avoid preconfigured evaluation callbacks interfering with
    # this controlled telemetry experiment.
    try:
        algo_cfg = (
            config.algo.config
        )

        if hasattr(
            algo_cfg,
            "eval_callbacks",
        ):
            old = (
                algo_cfg.eval_callbacks
            )

            set_attr_force(
                algo_cfg,
                "eval_callbacks",
                None,
            )

            changes.append({
                "path":
                    "root.algo.config.eval_callbacks",

                "old":
                    repr(old),

                "new":
                    "None",
            })

    except Exception:
        pass

    return changes


def configure_nominal_evaluation(config):
    """
    Build the deterministic nominal Classic MuJoCo deployment config.

    Reward definitions, policy configuration, controller gains, simulator
    timestep, control decimation, and termination definitions are untouched.
    """

    changes = []

    # RandomizationManager consumes these lifecycle dictionaries directly.
    # Empty dictionaries are the only complete way to disable terms that use
    # nonstandard flags (enable_link_mass, enable_pd_gain) or no flag at all
    # (randomize_dof_state).
    old_randomization = getattr(
        config,
        "randomization",
        None,
    )

    if old_randomization is None:
        raise RuntimeError(
            "ExperimentConfig has no randomization configuration"
        )

    from holosoma.config_types.randomization import (
        RandomizationManagerCfg,
    )

    old_term_names = {
        stage: sorted(
            getattr(
                old_randomization,
                f"{stage}_terms",
            ).keys()
        )
        for stage in (
            "setup",
            "reset",
            "step",
        )
    }

    nominal_randomization = RandomizationManagerCfg(
        setup_terms={},
        reset_terms={},
        step_terms={},
        ignore_unsupported=False,
    )

    if not set_attr_force(
        config,
        "randomization",
        nominal_randomization,
    ):
        raise RuntimeError(
            "Could not replace randomization configuration"
        )

    changes.append({
        "path": "root.randomization",
        "old": old_term_names,
        "new": {
            "setup": [],
            "reset": [],
            "step": [],
            "ignore_unsupported": False,
        },
    })

    # Observation noise is training-time stochasticity. Disable it in every
    # group while preserving the exact terms, ordering, scaling, and clipping.
    observation = getattr(
        config,
        "observation",
        None,
    )

    if observation is None:
        raise RuntimeError(
            "ExperimentConfig has no observation configuration"
        )

    nominal_groups = {}

    for group_name, group_cfg in (
        observation.groups.items()
    ):
        nominal_groups[group_name] = (
            dataclasses.replace(
                group_cfg,
                enable_noise=False,
            )
        )

        if group_cfg.enable_noise:
            changes.append({
                "path": (
                    "root.observation.groups."
                    f"{group_name}.enable_noise"
                ),
                "old": True,
                "new": False,
            })

    nominal_observation = dataclasses.replace(
        observation,
        groups=nominal_groups,
    )

    if not set_attr_force(
        config,
        "observation",
        nominal_observation,
    ):
        raise RuntimeError(
            "Could not disable observation noise"
        )

    # FastSAC calls callback.on_pre_evaluate_policy() before env.reset().
    # LocomotionCommand.reset() would otherwise resample a nonzero command for
    # the first actor observation. Make that native reset deterministic-zero.
    command = getattr(
        config,
        "command",
        None,
    )

    if command is None:
        raise RuntimeError(
            "ExperimentConfig has no command configuration"
        )

    nominal_setup_terms = dict(
        command.setup_terms
    )

    locomotion_command = nominal_setup_terms.get(
        "locomotion_command"
    )

    if locomotion_command is None:
        raise RuntimeError(
            "locomotion_command setup term is missing"
        )

    command_params = copy.deepcopy(
        locomotion_command.params
    )
    command_params["command_ranges"] = {
        "lin_vel_x": [0.0, 0.0],
        "lin_vel_y": [0.0, 0.0],
        "ang_vel_yaw": [0.0, 0.0],
        "heading": [0.0, 0.0],
    }
    command_params["stand_prob"] = 1.0

    nominal_setup_terms[
        "locomotion_command"
    ] = dataclasses.replace(
        locomotion_command,
        params=command_params,
    )

    locomotion_gait = nominal_setup_terms.get(
        "locomotion_gait"
    )

    if locomotion_gait is not None:
        gait_params = copy.deepcopy(
            locomotion_gait.params
        )
        gait_params[
            "gait_period_randomization_width"
        ] = 0.0
        gait_params[
            "randomize_phase"
        ] = False
        nominal_setup_terms[
            "locomotion_gait"
        ] = dataclasses.replace(
            locomotion_gait,
            params=gait_params,
        )

    nominal_command = dataclasses.replace(
        command,
        setup_terms=nominal_setup_terms,
    )

    if not set_attr_force(
        config,
        "command",
        nominal_command,
    ):
        raise RuntimeError(
            "Could not make zero-command setup deterministic"
        )

    changes.append({
        "path": (
            "root.command.setup_terms."
            "locomotion_command.params"
        ),
        "old": repr(
            locomotion_command.params
        ),
        "new": repr(
            command_params
        ),
    })

    if locomotion_gait is not None:
        changes.append({
            "path": (
                "root.command.setup_terms."
                "locomotion_gait.params"
            ),
            "old": repr(
                locomotion_gait.params
            ),
            "new": repr(
                gait_params
            ),
        })

    # Use the repository's locomotion plane, but do not reintroduce the
    # training spawn defaults carried by TERRAIN_DEFAULTS.
    from holosoma.config_values.terrain import (
        DEFAULTS as TERRAIN_DEFAULTS,
    )

    selected_key = (
        "terrain_locomotion_plane"
    )

    if selected_key not in TERRAIN_DEFAULTS:
        raise RuntimeError(
            "terrain_locomotion_plane is missing from terrain defaults"
        )

    old_terrain = getattr(
        config,
        "terrain",
        None,
    )
    new_terrain = copy.deepcopy(
        TERRAIN_DEFAULTS[
            selected_key
        ]
    )
    deterministic_spawn = dataclasses.replace(
        new_terrain.terrain_term.spawn,
        randomize_tiles=False,
        xy_offset_range=0.0,
    )
    new_terrain = dataclasses.replace(
        new_terrain,
        terrain_term=dataclasses.replace(
            new_terrain.terrain_term,
            spawn=deterministic_spawn,
        ),
    )

    if not set_attr_force(
        config,
        "terrain",
        new_terrain,
    ):
        raise RuntimeError(
            "Could not install nominal plane terrain"
        )

    changes.append({
        "path": "root.terrain",
        "old": repr(
            old_terrain
        ),
        "new": (
            "TERRAIN_DEFAULTS"
            f"[{selected_key!r}]"
            " with deterministic eval spawn"
        ),
    })

    remaining_terms = [
        f"{stage}:{name}"
        for stage in (
            "setup",
            "reset",
            "step",
        )
        for name in getattr(
            config.randomization,
            f"{stage}_terms",
        )
    ]

    noisy_groups = [
        name
        for name, group in
        config.observation.groups.items()
        if group.enable_noise
    ]

    spawn = (
        config
        .terrain
        .terrain_term
        .spawn
    )

    if remaining_terms:
        raise RuntimeError(
            "Randomization manager still contains terms: "
            + ", ".join(
                remaining_terms
            )
        )

    if noisy_groups:
        raise RuntimeError(
            "Observation noise remains enabled: "
            + ", ".join(
                noisy_groups
            )
        )

    if (
        spawn.randomize_tiles
        or float(
            spawn.xy_offset_range
        ) != 0.0
    ):
        raise RuntimeError(
            "Terrain spawn is not deterministic"
        )

    return (
        changes,
        selected_key,
        remaining_terms,
    )


def quaternion_roll_pitch_xyzw(q):

    x, y, z, w = [
        float(v)
        for v in q
    ]

    sinr = (
        2.0
        * (
            w * x
            + y * z
        )
    )

    cosr = (
        1.0
        - 2.0
        * (
            x * x
            + y * y
        )
    )

    roll = math.atan2(
        sinr,
        cosr,
    )

    sinp = (
        2.0
        * (
            w * y
            - z * x
        )
    )

    sinp = max(
        -1.0,
        min(
            1.0,
            sinp,
        ),
    )

    pitch = math.asin(
        sinp
    )

    return roll, pitch


def find_index(names, exact, fallback_terms):

    if exact in names:
        return names.index(
            exact
        )

    for index, name in enumerate(
        names
    ):

        lower = (
            name.lower()
        )

        if all(
            term in lower
            for term
            in fallback_terms
        ):
            return index

    return None


def zero_commands(env):
    """
    Force all known command buffers to zero before every control step.
    """

    tensors_zeroed = []

    # MuJoCo direct command tensor.
    simulator = getattr(
        env,
        "simulator",
        None,
    )

    if simulator is not None:

        commands = getattr(
            simulator,
            "commands",
            None,
        )

        if torch.is_tensor(
            commands
        ):
            commands.zero_()

            tensors_zeroed.append(
                "env.simulator.commands"
            )

    # Environment-level command tensor, if present.
    commands = getattr(
        env,
        "commands",
        None,
    )

    if torch.is_tensor(
        commands
    ):
        commands.zero_()

        tensors_zeroed.append(
            "env.commands"
        )

    # Command-manager term buffers.
    manager = getattr(
        env,
        "command_manager",
        None,
    )

    terms = getattr(
        manager,
        "_term_instances",
        {},
    )

    if isinstance(
        terms,
        dict,
    ):

        for term_name, term in (
            terms.items()
        ):

            for attr in (
                "commands",
                "command",
            ):

                value = getattr(
                    term,
                    attr,
                    None,
                )

                if torch.is_tensor(
                    value
                ):
                    value.zero_()

                    tensors_zeroed.append(
                        f"command_manager."
                        f"{term_name}."
                        f"{attr}"
                    )

    return sorted(
        set(
            tensors_zeroed
        )
    )


def get_control_dt(env):

    value = getattr(
        env,
        "dt",
        None,
    )

    if value is not None:

        try:
            return float(
                value
            )
        except Exception:
            pass

    sim = getattr(
        env,
        "simulator",
        None,
    )

    sim_dt = getattr(
        sim,
        "sim_dt",
        None,
    )

    try:
        decimation = (
            sim
            .simulator_config
            .sim
            .control_decimation
        )

        return (
            float(sim_dt)
            * int(decimation)
        )

    except Exception:
        return None



def _capture_native_control_state(env):
    """
    Snapshot the genuine post-physics state before BaseTask resets an
    environment.  This preserves the terminating state rather than recording
    the already-reset state visible after env.step() returns.
    """

    from holosoma.managers.observation.terms.locomotion import (
        get_base_ang_vel,
        get_base_lin_vel,
    )

    sim = env.simulator

    # Tensor proxies are explicitly indexed before conversion, matching
    # tensor_views.py and the repository's own observation functions.
    root = to_numpy(
        sim.robot_root_states[0]
    ).copy()
    dof_pos = to_numpy(
        sim.dof_pos[0]
    ).copy()
    dof_vel = to_numpy(
        sim.dof_vel[0]
    ).copy()
    lin_vel = to_numpy(
        get_base_lin_vel(
            env
        )[0]
    ).copy()
    ang_vel = to_numpy(
        get_base_ang_vel(
            env
        )[0]
    ).copy()
    rigid_body_pos = to_numpy(
        sim._rigid_body_pos[0]
    ).copy()
    commands = to_numpy(
        env.command_manager.commands[0]
    ).copy()
    actions = to_numpy(
        env.action_manager.action[0]
    ).copy()

    joint_term = env.action_manager.get_term(
        "joint_control"
    )

    if joint_term is None:
        raise RuntimeError(
            "joint_control action term is missing"
        )

    applied_actions = to_numpy(
        joint_term._actions_after_delay[0]
    ).copy()
    action_scales = to_numpy(
        joint_term.action_scales
    ).copy()
    default_dof_pos = to_numpy(
        env.default_dof_pos[0]
    ).copy()
    pd_targets = (
        applied_actions
        * action_scales
        + default_dof_pos
    )
    torques = to_numpy(
        joint_term.torques[0]
    ).copy()

    reset_flag = bool(
        int(
            to_numpy(
                env.reset_buf
            )[0]
        )
    )
    timeout_flag = bool(
        to_numpy(
            env.time_out_buf
        )[0]
    )

    termination_manager = (
        env.termination_manager
    )
    non_timeout_names = [
        name
        for name, cfg in zip(
            termination_manager._term_names,
            termination_manager._term_cfgs,
        )
        if not cfg.is_timeout
    ]
    timeout_names = [
        name
        for name, cfg in zip(
            termination_manager._term_names,
            termination_manager._term_cfgs,
        )
        if cfg.is_timeout
    ]
    reasons = []

    if reset_flag and not timeout_flag:
        if len(non_timeout_names) == 1:
            reasons.extend(
                non_timeout_names
            )
        else:
            reasons.append(
                "non_timeout_termination"
            )

    if timeout_flag:
        if len(timeout_names) == 1:
            reasons.extend(
                timeout_names
            )
        else:
            reasons.append(
                "timeout"
            )

    return {
        "root": root,
        "dof_pos": dof_pos,
        "dof_vel": dof_vel,
        "lin_vel": lin_vel,
        "ang_vel": ang_vel,
        "rigid_body_pos": rigid_body_pos,
        "commands": commands,
        "actions": actions,
        "pd_targets": pd_targets,
        "torques": torques,
        "reset_flag": reset_flag,
        "timeout_flag": timeout_flag,
        "termination_reason": (
            ",".join(
                reasons
            )
            if reasons
            else ""
        ),
        "episode_length": int(
            to_numpy(
                env.episode_length_buf
            )[0]
        ),
    }


def install_nominal_runtime_instrumentation(env):
    """
    Install analysis-side deterministic reset behavior and a pre-reset native
    state snapshot. No repository source module or checkpoint is modified.
    """

    # Empty randomization config intentionally omits the setup hook that
    # normally creates these attributes.  Define their nominal values for the
    # action manager and expose explicit runtime proof.
    nominal_flags = {
        "_randomize_ctrl_delay": False,
        "_randomize_push_robots": False,
        "_randomize_dof_pos_bias": False,
        "_randomize_base_com": False,
        "_randomize_link_mass": False,
        "_randomize_base_mass": False,
        "_randomize_friction": False,
    }

    for name, value in (
        nominal_flags.items()
    ):
        setattr(
            env,
            name,
            value,
        )

    env._ctrl_delay_step_range = [
        0,
        0,
    ]

    command_term = (
        env
        .command_manager
        .get_state(
            "locomotion_command"
        )
    )

    if command_term is None:
        raise RuntimeError(
            "locomotion_command runtime state is missing"
        )

    command_term.command_ranges = {
        "lin_vel_x": (
            0.0,
            0.0,
        ),
        "lin_vel_y": (
            0.0,
            0.0,
        ),
        "ang_vel_yaw": (
            0.0,
            0.0,
        ),
        "heading": (
            0.0,
            0.0,
        ),
    }
    command_term.stand_prob = 1.0
    zero_commands(
        env
    )

    def deterministic_reset_dofs(
        self,
        env_ids,
        target_state=None,
    ):
        if target_state is not None:
            self.simulator.dof_pos[
                env_ids
            ] = target_state[..., 0]
            self.simulator.dof_vel[
                env_ids
            ] = target_state[..., 1]
            return

        self.simulator.dof_pos[
            env_ids
        ] = self.default_dof_pos[
            env_ids
        ]
        self.simulator.dof_vel[
            env_ids
        ] = 0.0

    def deterministic_reset_root_states(
        self,
        env_ids,
        target_root_states=None,
    ):
        if target_root_states is not None:
            root_states = (
                target_root_states.clone()
            )
        else:
            root_states = (
                self
                .base_init_state
                .unsqueeze(0)
                .repeat(
                    len(env_ids),
                    1,
                )
            )

        origins = (
            self
            .terrain_manager
            .get_state(
                "locomotion_terrain"
            )
            .env_origins[
                env_ids
            ]
        )
        root_states[:, :3] += origins
        self.simulator.robot_root_states[
            env_ids
        ] = root_states

    env._reset_dofs = types.MethodType(
        deterministic_reset_dofs,
        env,
    )
    env._reset_root_states = types.MethodType(
        deterministic_reset_root_states,
        env,
    )
    env._analysis_nominal_reset_installed = (
        True
    )

    original_check_termination = (
        env._check_termination
    )

    def instrumented_check_termination(
        self
    ):
        original_check_termination()
        self._analysis_step_snapshot = (
            _capture_native_control_state(
                self
            )
        )

    env._check_termination = types.MethodType(
        instrumented_check_termination,
        env,
    )

    return nominal_flags


def build_runtime_proof(
    env,
    config,
    nominal_flags,
):
    import mujoco

    sim = env.simulator
    model = sim.root_model
    data = sim.root_data
    terrain_state = (
        env
        .terrain_manager
        .get_state(
            "locomotion_terrain"
        )
    )
    terrain_name = terrain_state.name
    terrain_geom_id = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_GEOM,
        terrain_name,
    )

    if terrain_geom_id < 0:
        raise RuntimeError(
            "Compiled MuJoCo terrain geom "
            f"{terrain_name!r} was not found"
        )

    terrain_geom_type = int(
        model.geom_type[
            terrain_geom_id
        ]
    )
    plane_geom_type = int(
        mujoco.mjtGeom.mjGEOM_PLANE
    )

    manager = env.randomization_manager
    manager_terms = {
        "setup": list(
            manager._setup_names
        ),
        "reset": list(
            manager._reset_names
        ),
        "step": list(
            manager._step_names
        ),
        "state": sorted(
            manager._state_terms.keys()
        ),
        "failed": sorted(
            manager._failed_randomizers
        ),
    }
    observation_noise = {
        name: bool(
            group.enable_noise
        )
        for name, group in
        env.observation_manager.cfg.groups.items()
    }
    joint_term = env.action_manager.get_term(
        "joint_control"
    )
    kp_scale = to_numpy(
        joint_term._kp_scale
    )
    kd_scale = to_numpy(
        joint_term._kd_scale
    )
    command_max_abs = float(
        np.max(
            np.abs(
                to_numpy(
                    env.command_manager.commands
                )
            )
        )
    )

    proof = {
        "backend_type": (
            f"{type(sim.backend).__module__}."
            f"{type(sim.backend).__name__}"
        ),
        "simulator_type": (
            f"{type(sim).__module__}."
            f"{type(sim).__name__}"
        ),
        "num_envs": int(
            env.num_envs
        ),
        "control_dt": get_control_dt(
            env
        ),
        "root_state_view_type": (
            f"{type(sim.robot_root_states).__module__}."
            f"{type(sim.robot_root_states).__name__}"
        ),
        "root_state_view_shape": list(
            sim.robot_root_states.shape
        ),
        "root_state_index_type": (
            f"{type(sim.robot_root_states[0]).__module__}."
            f"{type(sim.robot_root_states[0]).__name__}"
        ),
        "dof_pos_view_type": (
            f"{type(sim.dof_pos).__module__}."
            f"{type(sim.dof_pos).__name__}"
        ),
        "dof_pos_view_shape": list(
            sim.dof_pos.shape
        ),
        "dof_pos_index_type": (
            f"{type(sim.dof_pos[0]).__module__}."
            f"{type(sim.dof_pos[0]).__name__}"
        ),
        "rigid_body_pos_type": (
            f"{type(sim._rigid_body_pos).__module__}."
            f"{type(sim._rigid_body_pos).__name__}"
        ),
        "rigid_body_pos_shape": list(
            sim._rigid_body_pos.shape
        ),
        "classic_qpos_type": (
            f"{type(data.qpos).__module__}."
            f"{type(data.qpos).__name__}"
        ),
        "classic_qpos_shape": list(
            data.qpos.shape
        ),
        "classic_qvel_type": (
            f"{type(data.qvel).__module__}."
            f"{type(data.qvel).__name__}"
        ),
        "classic_qvel_shape": list(
            data.qvel.shape
        ),
        "randomization_manager_terms": (
            manager_terms
        ),
        "randomization_ignore_unsupported": bool(
            manager.cfg.ignore_unsupported
        ),
        "runtime_randomization_flags": {
            name: bool(
                getattr(
                    env,
                    name,
                )
            )
            for name in nominal_flags
        },
        "observation_noise_enabled": (
            observation_noise
        ),
        "action_delay_enabled": bool(
            env._randomize_ctrl_delay
        ),
        "torque_rfi_enabled": bool(
            joint_term._randomize_torque_rfi
        ),
        "kp_scale_min": float(
            np.min(
                kp_scale
            )
        ),
        "kp_scale_max": float(
            np.max(
                kp_scale
            )
        ),
        "kd_scale_min": float(
            np.min(
                kd_scale
            )
        ),
        "kd_scale_max": float(
            np.max(
                kd_scale
            )
        ),
        "deterministic_reset_installed": bool(
            env._analysis_nominal_reset_installed
        ),
        "reset_event_count": len(
            env.reset_manager.events
        ),
        "command_max_abs_before_rollout": (
            command_max_abs
        ),
        "terrain_config_mesh_type": str(
            config.terrain.terrain_term.mesh_type
        ),
        "terrain_runtime_mesh_type": str(
            terrain_state.mesh_type
        ),
        "terrain_spawn_randomize_tiles": bool(
            config
            .terrain
            .terrain_term
            .spawn
            .randomize_tiles
        ),
        "terrain_spawn_xy_offset_range": float(
            config
            .terrain
            .terrain_term
            .spawn
            .xy_offset_range
        ),
        "compiled_terrain_geom_name": (
            terrain_name
        ),
        "compiled_terrain_geom_id": int(
            terrain_geom_id
        ),
        "compiled_terrain_geom_type": (
            terrain_geom_type
        ),
        "compiled_plane_geom_type": (
            plane_geom_type
        ),
        "compiled_terrain_is_plane": (
            terrain_geom_type
            == plane_geom_type
        ),
        "compiled_model_nhfield": int(
            model.nhfield
        ),
    }

    if (
        not proof[
            "backend_type"
        ].endswith(
            ".ClassicBackend"
        )
    ):
        raise RuntimeError(
            "Runtime backend is not ClassicBackend"
        )

    if any(
        manager_terms.values()
    ):
        raise RuntimeError(
            "Runtime randomization manager is not empty"
        )

    if any(
        observation_noise.values()
    ):
        raise RuntimeError(
            "Runtime observation noise is enabled"
        )

    if any(
        proof[
            "runtime_randomization_flags"
        ].values()
    ):
        raise RuntimeError(
            "A runtime randomization flag is enabled"
        )

    if (
        proof[
            "action_delay_enabled"
        ]
        or proof[
            "torque_rfi_enabled"
        ]
    ):
        raise RuntimeError(
            "Control randomization remains enabled"
        )

    if not (
        np.allclose(
            kp_scale,
            1.0,
        )
        and np.allclose(
            kd_scale,
            1.0,
        )
    ):
        raise RuntimeError(
            "PD gain scales are not nominal ones"
        )

    if not proof[
        "compiled_terrain_is_plane"
    ]:
        raise RuntimeError(
            "Compiled terrain geom is not mjGEOM_PLANE"
        )

    if proof[
        "compiled_model_nhfield"
    ] != 0:
        raise RuntimeError(
            "Compiled nominal model unexpectedly contains a heightfield"
        )

    return proof

class TelemetryCallback:

    def __init__(
        self,
        *,
        env,
        policy_name,
        checkpoint,
        output_csv,
    ):

        self.env = env
        self.policy_name = policy_name
        self.checkpoint = checkpoint
        self.output_csv = output_csv
        self.rows = []
        self.zeroed_buffers = []
        self.control_dt = get_control_dt(
            env
        )
        self.dof_names = list(
            getattr(
                env.simulator,
                "dof_names",
                [],
            )
        )
        self.body_names = list(
            getattr(
                env.simulator,
                "body_names",
                [],
            )
        )

        self.left_hip = find_index(
            self.dof_names,
            "left_hip_roll_joint",
            (
                "left",
                "hip",
                "roll",
            ),
        )
        self.right_hip = find_index(
            self.dof_names,
            "right_hip_roll_joint",
            (
                "right",
                "hip",
                "roll",
            ),
        )

        left_foot_list_index = find_index(
            self.body_names,
            "left_foot_contact_point",
            (
                "left",
                "foot",
            ),
        )
        right_foot_list_index = find_index(
            self.body_names,
            "right_foot_contact_point",
            (
                "right",
                "foot",
            ),
        )

        if (
            left_foot_list_index is None
            or right_foot_list_index is None
        ):
            raise RuntimeError(
                "Could not resolve both foot body names"
            )

        self.left_foot_name = self.body_names[
            left_foot_list_index
        ]
        self.right_foot_name = self.body_names[
            right_foot_list_index
        ]

        # MuJoCo's rigid-body tensor is indexed by compiled body ID and includes
        # the world body.  body_names excludes world, so list.index() is off by
        # one.  Use the simulator's native resolver.
        self.left_foot = (
            env
            .simulator
            .find_rigid_body_indice(
                self.left_foot_name
            )
        )
        self.right_foot = (
            env
            .simulator
            .find_rigid_body_indice(
                self.right_foot_name
            )
        )

    def on_pre_evaluate_policy(
        self
    ):

        self.zeroed_buffers = zero_commands(
            self.env
        )

        print(
            "control_dt="
            f"{self.control_dt}"
        )
        print(
            "num_dofs="
            f"{len(self.dof_names)}"
        )
        print(
            "left_hip_roll_index="
            f"{self.left_hip}"
        )
        print(
            "right_hip_roll_index="
            f"{self.right_hip}"
        )
        print(
            "left_foot_name="
            f"{self.left_foot_name}"
        )
        print(
            "left_foot_mujoco_body_id="
            f"{self.left_foot}"
        )
        print(
            "right_foot_name="
            f"{self.right_foot_name}"
        )
        print(
            "right_foot_mujoco_body_id="
            f"{self.right_foot}"
        )
        print(
            "zeroed_command_buffers="
            + ",".join(
                self.zeroed_buffers
            )
        )

    def on_pre_eval_env_step(
        self,
        actor_state,
    ):

        zero_commands(
            self.env
        )

        return actor_state

    def on_post_eval_env_step(
        self,
        actor_state,
    ):

        snapshot = getattr(
            self.env,
            "_analysis_step_snapshot",
            None,
        )

        if snapshot is None:
            raise RuntimeError(
                "Native pre-reset telemetry snapshot is missing"
            )

        root = snapshot[
            "root"
        ]
        quat = root[3:7]
        roll, pitch = (
            quaternion_roll_pitch_xyzw(
                quat
            )
        )
        dof_pos = snapshot[
            "dof_pos"
        ]
        dof_vel = snapshot[
            "dof_vel"
        ]
        lin = snapshot[
            "lin_vel"
        ]
        ang = snapshot[
            "ang_vel"
        ]
        commands = snapshot[
            "commands"
        ]
        actions = snapshot[
            "actions"
        ]
        pd_targets = snapshot[
            "pd_targets"
        ]
        torques = snapshot[
            "torques"
        ]
        rigid = snapshot[
            "rigid_body_pos"
        ]

        if actions.shape != (
            29,
        ):
            raise RuntimeError(
                "Unexpected applied action shape: "
                f"{actions.shape}"
            )

        left_foot_y = float(
            rigid[
                self.left_foot,
                1,
            ]
        )
        right_foot_y = float(
            rigid[
                self.right_foot,
                1,
            ]
        )
        stance = abs(
            left_foot_y
            - right_foot_y
        )
        left_hip = (
            float(
                dof_pos[
                    self.left_hip
                ]
            )
            if self.left_hip is not None
            else math.nan
        )
        right_hip = (
            float(
                dof_pos[
                    self.right_hip
                ]
            )
            if self.right_hip is not None
            else math.nan
        )

        step = int(
            actor_state[
                "step"
            ]
        )
        timestamp = (
            (step + 1)
            * self.control_dt
            if self.control_dt is not None
            else math.nan
        )
        cmd_vx = float(
            commands[0]
        )
        cmd_vy = float(
            commands[1]
        )
        cmd_wz = float(
            commands[2]
        )
        actual_vx = float(
            lin[0]
        )
        actual_vy = float(
            lin[1]
        )
        actual_wz = float(
            ang[2]
        )
        reset_flag = int(
            snapshot[
                "reset_flag"
            ]
        )
        timeout_flag = int(
            snapshot[
                "timeout_flag"
            ]
        )

        row = {
            "timestamp": timestamp,
            "trial_id": (
                f"{self.policy_name}_zero"
            ),
            "policy_name": self.policy_name,
            "telemetry_source": (
                "native_post_physics_pre_reset"
            ),
            "checkpoint": self.checkpoint,
            "control_step": step,
            "episode_length": snapshot[
                "episode_length"
            ],
            "cmd_vx": cmd_vx,
            "cmd_vy": cmd_vy,
            "cmd_wz": cmd_wz,
            "actual_vx": actual_vx,
            "actual_vy": actual_vy,
            "actual_wz": actual_wz,
            "error_vx": (
                cmd_vx
                - actual_vx
            ),
            "error_vy": (
                cmd_vy
                - actual_vy
            ),
            "error_wz": (
                cmd_wz
                - actual_wz
            ),
            "base_roll": roll,
            "base_pitch": pitch,
            "base_height": float(
                root[2]
            ),
            "left_hip_roll": left_hip,
            "right_hip_roll": right_hip,
            "left_foot_y": left_foot_y,
            "right_foot_y": right_foot_y,
            "foot_lateral_separation": stance,
            "foot_lateral_frame": "world_y",
            "fall_flag": reset_flag,
            "reset_flag": reset_flag,
            "timeout_flag": timeout_flag,
            "termination_reason": snapshot[
                "termination_reason"
            ],
        }

        for index in range(
            29
        ):
            row[
                f"action_{index}"
            ] = float(
                actions[index]
            )
            row[
                f"joint_q_{index}"
            ] = float(
                dof_pos[index]
            )
            row[
                f"joint_dq_{index}"
            ] = float(
                dof_vel[index]
            )
            row[
                f"pd_target_{index}"
            ] = float(
                pd_targets[index]
            )
            row[
                f"torque_last_substep_{index}"
            ] = float(
                torques[index]
            )

        self.rows.append(
            row
        )

        return actor_state

    def on_post_evaluate_policy(
        self
    ):

        if not self.rows:
            raise RuntimeError(
                "No telemetry rows captured"
            )

        columns = list(
            self.rows[0].keys()
        )

        with self.output_csv.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as f:
            writer = csv.DictWriter(
                f,
                fieldnames=columns,
            )
            writer.writeheader()
            writer.writerows(
                self.rows
            )


def compute_summary(
    csv_path,
    summary_path,
):

    with csv_path.open(
        newline="",
        encoding="utf-8",
    ) as f:

        rows = list(
            csv.DictReader(f)
        )

    def values(name):

        result = []

        for row in rows:

            try:
                value = float(
                    row[name]
                )
            except Exception:
                continue

            if math.isfinite(
                value
            ):
                result.append(
                    value
                )

        return np.asarray(
            result,
            dtype=float,
        )

    vx = values(
        "actual_vx"
    )

    vy = values(
        "actual_vy"
    )

    wz = values(
        "actual_wz"
    )

    roll = values(
        "base_roll"
    )

    pitch = values(
        "base_pitch"
    )

    height = values(
        "base_height"
    )

    lhip = values(
        "left_hip_roll"
    )

    rhip = values(
        "right_hip_roll"
    )

    stance = values(
        "foot_lateral_separation"
    )

    actions = []

    for row in rows:

        action = []

        valid = True

        for index in range(
            29
        ):
            try:
                value = float(
                    row[
                        f"action_{index}"
                    ]
                )
            except Exception:
                valid = False
                break

            if not math.isfinite(
                value
            ):
                valid = False
                break

            action.append(
                value
            )

        if valid:
            actions.append(
                action
            )

    actions = np.asarray(
        actions,
        dtype=float,
    )

    def rms(x):
        return (
            float(
                np.sqrt(
                    np.mean(
                        np.square(x)
                    )
                )
            )
            if x.size
            else None
        )

    def abs_mean(x):
        return (
            float(
                np.mean(
                    np.abs(x)
                )
            )
            if x.size
            else None
        )

    def p95_abs(x):
        return (
            float(
                np.percentile(
                    np.abs(x),
                    95,
                )
            )
            if x.size
            else None
        )

    summary = {
        "rows":
            len(rows),

        "vx_rms":
            rms(vx),

        "vy_rms":
            rms(vy),

        "wz_rms":
            rms(wz),

        "roll_rms":
            rms(roll),

        "pitch_rms":
            rms(pitch),

        "base_height_mean":
            (
                float(
                    np.mean(height)
                )
                if height.size
                else None
            ),

        "base_height_std":
            (
                float(
                    np.std(height)
                )
                if height.size
                else None
            ),

        "left_hip_roll_abs_mean":
            abs_mean(lhip),

        "left_hip_roll_abs_p95":
            p95_abs(lhip),

        "right_hip_roll_abs_mean":
            abs_mean(rhip),

        "right_hip_roll_abs_p95":
            p95_abs(rhip),

        "stance_mean":
            (
                float(
                    np.mean(stance)
                )
                if stance.size
                else None
            ),

        "stance_p95":
            (
                float(
                    np.percentile(
                        stance,
                        95,
                    )
                )
                if stance.size
                else None
            ),

        "fall_or_reset_count":
            int(
                sum(
                    int(
                        float(
                            row[
                                "fall_flag"
                            ]
                        )
                    )
                    for row in rows
                )
            ),
    }

    if actions.size:

        summary[
            "action_rms"
        ] = rms(
            actions
        )

        summary[
            "action_peak_abs"
        ] = float(
            np.max(
                np.abs(
                    actions
                )
            )
        )

        if len(
            actions
        ) > 1:

            delta = np.diff(
                actions,
                axis=0,
            )

            summary[
                "action_rate_rms_per_step"
            ] = rms(
                delta
            )

            summary[
                "action_total_variation"
            ] = float(
                np.sum(
                    np.linalg.norm(
                        delta,
                        axis=1,
                    )
                )
            )

        else:

            summary[
                "action_rate_rms_per_step"
            ] = None

            summary[
                "action_total_variation"
            ] = None

    summary_path.write_text(
        json.dumps(
            summary,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    return summary



def validate_telemetry(
    csv_path,
    expected_steps,
    control_dt,
):
    with csv_path.open(
        newline="",
        encoding="utf-8",
    ) as stream:
        rows = list(
            csv.DictReader(
                stream
            )
        )

    if len(rows) != expected_steps:
        raise RuntimeError(
            "Telemetry row count mismatch: "
            f"expected {expected_steps}, got {len(rows)}"
        )

    expected_control_steps = list(
        range(
            expected_steps
        )
    )
    actual_control_steps = [
        int(
            row[
                "control_step"
            ]
        )
        for row in rows
    ]

    if (
        actual_control_steps
        != expected_control_steps
    ):
        raise RuntimeError(
            "Telemetry control steps are not contiguous"
        )

    timestamps = np.asarray(
        [
            float(
                row[
                    "timestamp"
                ]
            )
            for row in rows
        ],
        dtype=float,
    )
    expected_timestamps = (
        np.arange(
            1,
            expected_steps + 1,
            dtype=float,
        )
        * float(
            control_dt
        )
    )

    if not np.allclose(
        timestamps,
        expected_timestamps,
        rtol=0.0,
        atol=1e-12,
    ):
        raise RuntimeError(
            "Telemetry timestamps do not match control time"
        )

    required_finite = [
        "timestamp",
        "cmd_vx",
        "cmd_vy",
        "cmd_wz",
        "actual_vx",
        "actual_vy",
        "actual_wz",
        "error_vx",
        "error_vy",
        "error_wz",
        "base_roll",
        "base_pitch",
        "base_height",
        "left_hip_roll",
        "right_hip_roll",
        "left_foot_y",
        "right_foot_y",
        "foot_lateral_separation",
        "fall_flag",
        "reset_flag",
        "timeout_flag",
    ]

    for index in range(
        29
    ):
        required_finite.extend([
            f"action_{index}",
            f"joint_q_{index}",
            f"joint_dq_{index}",
            f"pd_target_{index}",
            f"torque_last_substep_{index}",
        ])

    for column in required_finite:
        values = np.asarray(
            [
                float(
                    row[
                        column
                    ]
                )
                for row in rows
            ],
            dtype=float,
        )

        if not np.all(
            np.isfinite(
                values
            )
        ):
            raise RuntimeError(
                "Non-finite telemetry in "
                f"{column}"
            )

    commands = np.asarray(
        [
            [
                float(
                    row[
                        "cmd_vx"
                    ]
                ),
                float(
                    row[
                        "cmd_vy"
                    ]
                ),
                float(
                    row[
                        "cmd_wz"
                    ]
                ),
            ]
            for row in rows
        ],
        dtype=float,
    )
    command_max_abs = float(
        np.max(
            np.abs(
                commands
            )
        )
    )

    if command_max_abs != 0.0:
        raise RuntimeError(
            "Nonzero command found in zero-command trial: "
            f"{command_max_abs}"
        )

    sources = sorted({
        row[
            "telemetry_source"
        ]
        for row in rows
    })

    if sources != [
        "native_post_physics_pre_reset"
    ]:
        raise RuntimeError(
            "Unexpected telemetry source: "
            f"{sources}"
        )

    reset_rows = [
        row
        for row in rows
        if int(
            float(
                row[
                    "reset_flag"
                ]
            )
        )
    ]
    missing_reasons = [
        row[
            "control_step"
        ]
        for row in reset_rows
        if not row[
            "termination_reason"
        ]
    ]

    if missing_reasons:
        raise RuntimeError(
            "Reset rows lack termination reason: "
            + ", ".join(
                missing_reasons
            )
        )

    reason_counts = {}

    for row in reset_rows:
        reason = row[
            "termination_reason"
        ]
        reason_counts[reason] = (
            reason_counts.get(
                reason,
                0,
            )
            + 1
        )

    return {
        "expected_rows": int(
            expected_steps
        ),
        "captured_rows": len(
            rows
        ),
        "control_steps_contiguous": True,
        "finite_required_telemetry": True,
        "command_max_abs": (
            command_max_abs
        ),
        "first_timestamp": float(
            timestamps[0]
        ),
        "final_timestamp": float(
            timestamps[-1]
        ),
        "expected_duration_s": float(
            expected_steps
            * control_dt
        ),
        "telemetry_sources": sources,
        "reset_count": len(
            reset_rows
        ),
        "termination_reason_counts": (
            reason_counts
        ),
        "policy_names": sorted({
            row[
                "policy_name"
            ]
            for row in rows
        }),
        "checkpoint_labels": sorted({
            row[
                "checkpoint"
            ]
            for row in rows
        }),
    }

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--checkpoint",
        required=True,
        type=Path,
    )

    parser.add_argument(
        "--policy-name",
        required=True,
    )

    parser.add_argument(
        "--checkpoint-label",
        required=True,
    )

    parser.add_argument(
        "--steps",
        type=int,
        default=500,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=424242,
    )

    parser.add_argument(
        "--out-dir",
        required=True,
        type=Path,
    )

    args = parser.parse_args()

    checkpoint = (
        args.checkpoint
        .resolve()
    )

    out = (
        args.out_dir
        .resolve()
    )

    out.mkdir(
        parents=True,
        exist_ok=True,
    )

    if not checkpoint.is_file():
        raise FileNotFoundError(
            checkpoint
        )

    print(
        "checkpoint="
        f"{checkpoint}"
    )

    print(
        "policy_name="
        f"{args.policy_name}"
    )

    print(
        "steps="
        f"{args.steps}"
    )

    print(
        "seed="
        f"{args.seed}"
    )

    # --------------------------------------------------------
    # Reconstruct the ExperimentConfig using HoloSoma's own
    # checkpoint loader. Checkpoints store experiment_config
    # as a plain dictionary, so using the raw checkpoint value
    # directly is incorrect.
    #
    # This is the same native reconstruction path used by
    # eval_agent.py.
    # --------------------------------------------------------

    from holosoma.utils.eval_utils import (
        _load_config_from_checkpoint,
    )

    saved_config, saved_wandb_path = (
        _load_config_from_checkpoint(
            checkpoint
        )
    )

    print()
    print(
        "===== CONFIG RECONSTRUCTION ====="
    )

    print(
        "saved_config_type="
        f"{type(saved_config)}"
    )

    print(
        "saved_wandb_path="
        f"{saved_wandb_path}"
    )

    if not hasattr(
        saved_config,
        "get_eval_config",
    ):
        raise RuntimeError(
            "Native loader did not return "
            "an ExperimentConfig-compatible object: "
            f"{type(saved_config)}"
        )

    # Mirror eval_agent.py: start from the saved experiment's
    # evaluation configuration rather than training configuration.
    config = copy.deepcopy(
        saved_config.get_eval_config()
    )

    print(
        "eval_config_type="
        f"{type(config)}"
    )

    print(
        "algo_target="
        f"{config.algo._target_}"
    )

    print(
        "env_class="
        f"{config.env_class}"
    )

    changes = patch_config(
        config,
        args.steps,
        args.seed,
    )

    nominal_changes, terrain_key, remaining_randomization = (
        configure_nominal_evaluation(
            config
        )
    )

    changes.extend(
        nominal_changes
    )

    print()
    print(
        "===== NOMINAL EVALUATION OVERRIDES ====="
    )

    print(
        f"terrain_default="
        f"{terrain_key}"
    )

    print(
        f"randomization_changes="
        f"{len(nominal_changes)}"
    )

    print(
        f"enabled_randomizers_remaining="
        f"{len(remaining_randomization)}"
    )

    print(
        "training_randomization_enabled=NO"
    )

    print(
        "nominal_plane_requested=YES"
    )

    changes_path = (
        out
        / (
            args.policy_name
            + "_runtime_config_changes.json"
        )
    )

    changes_path.write_text(
        json.dumps(
            changes,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    print()
    print(
        "===== RUNTIME CONFIG CHANGES ====="
    )

    for change in changes:

        if any(
            key in change[
                "path"
            ].lower()
            for key in (
                "mujoco_backend",
                "num_envs",
                "device",
                "seed",
                "headless",
                "max_eval_steps",
            )
        ):

            print(
                f"{change['path']} | "
                f"{change['old']} -> "
                f"{change['new']}"
            )

    # Use the official evaluation-module helpers.
    import holosoma.eval_agent as eval_agent

    env = None

    simulation_app = None

    try:

        env, device, simulation_app = (
            eval_agent
            .setup_simulation_environment(
                config
            )
        )
        nominal_flags = (
            install_nominal_runtime_instrumentation(
                env
            )
        )
        runtime_proof = build_runtime_proof(
            env,
            config,
            nominal_flags,
        )
        runtime_proof.update({
            "policy_name": args.policy_name,
            "checkpoint_label": (
                args.checkpoint_label
            ),
            "checkpoint_path": str(
                checkpoint
            ),
            "checkpoint_sha256": (
                file_sha256(
                    checkpoint
                )
            ),
            "analysis_script_path": str(
                Path(
                    __file__
                ).resolve()
            ),
            "analysis_script_sha256": (
                file_sha256(
                    __file__
                )
            ),
            "seed": int(
                args.seed
            ),
            "runtime_proof_status": (
                "PRE_ROLLOUT_PASS"
            ),
        })
        runtime_proof_path = (
            out
            / (
                args.policy_name
                + "_runtime_proof.json"
            )
        )
        runtime_proof_path.write_text(
            json.dumps(
                runtime_proof,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

        print()
        print(
            "===== ACTUAL RUNTIME PROOF ====="
        )
        print(
            "backend_type="
            f"{runtime_proof['backend_type']}"
        )
        print(
            "runtime_randomization_terms="
            f"{runtime_proof['randomization_manager_terms']}"
        )
        print(
            "runtime_observation_noise="
            f"{runtime_proof['observation_noise_enabled']}"
        )
        print(
            "runtime_randomization_flags="
            f"{runtime_proof['runtime_randomization_flags']}"
        )
        print(
            "compiled_terrain_geom="
            f"{runtime_proof['compiled_terrain_geom_name']}"
        )
        print(
            "compiled_terrain_is_plane="
            f"{runtime_proof['compiled_terrain_is_plane']}"
        )
        print(
            "classic_qpos_shape="
            f"{runtime_proof['classic_qpos_shape']}"
        )
        print(
            "classic_qvel_shape="
            f"{runtime_proof['classic_qvel_shape']}"
        )


        algo_class = (
            eval_agent.get_class(
                config.algo._target_
            )
        )

        log_dir = (
            out
            / (
                args.policy_name
                + "_native_eval"
            )
        )

        log_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        algo = algo_class(
            device=device,
            env=env,
            config=config.algo.config,
            log_dir=str(
                log_dir
            ),
            multi_gpu_cfg=None,
        )

        algo.setup()

        algo.load(
            str(
                checkpoint
            )
        )

        telemetry_csv = (
            out
            / (
                args.policy_name
                + "_zero_command_telemetry.csv"
            )
        )

        callback = TelemetryCallback(
            env=env,
            policy_name=
                args.policy_name,

            checkpoint=
                args.checkpoint_label,

            output_csv=
                telemetry_csv,
        )

        # Ensure no built-in callback interferes.
        algo.eval_callbacks = [
            callback
        ]

        print()
        print(
            "===== START CLOSED-LOOP ROLLOUT ====="
        )

        algo.evaluate_policy(
            max_eval_steps=
                args.steps
        )
        validation = validate_telemetry(
            telemetry_csv,
            args.steps,
            get_control_dt(
                env
            ),
        )
        validation_path = (
            out
            / (
                args.policy_name
                + "_zero_command_validation.json"
            )
        )
        validation_path.write_text(
            json.dumps(
                validation,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )


        summary_path = (
            out
            / (
                args.policy_name
                + "_zero_command_summary.json"
            )
        )

        summary = (
            compute_summary(
                telemetry_csv,
                summary_path,
            )
        )
        runtime_proof.update({
            "runtime_proof_status": "PASS",
            "telemetry_validation": (
                validation
            ),
            "runtime_randomization_manager_terms_after": {
                "setup": list(
                    env
                    .randomization_manager
                    ._setup_names
                ),
                "reset": list(
                    env
                    .randomization_manager
                    ._reset_names
                ),
                "step": list(
                    env
                    .randomization_manager
                    ._step_names
                ),
                "state": sorted(
                    env
                    .randomization_manager
                    ._state_terms
                    .keys()
                ),
                "failed": sorted(
                    env
                    .randomization_manager
                    ._failed_randomizers
                ),
            },
            "command_max_abs_after_rollout": float(
                np.max(
                    np.abs(
                        to_numpy(
                            env
                            .command_manager
                            .commands
                        )
                    )
                )
            ),
            "artifacts": {
                "telemetry_csv": str(
                    telemetry_csv
                ),
                "telemetry_csv_sha256": (
                    file_sha256(
                        telemetry_csv
                    )
                ),
                "summary_json": str(
                    summary_path
                ),
                "summary_json_sha256": (
                    file_sha256(
                        summary_path
                    )
                ),
                "validation_json": str(
                    validation_path
                ),
                "validation_json_sha256": (
                    file_sha256(
                        validation_path
                    )
                ),
                "runtime_config_changes_json": str(
                    changes_path
                ),
                "runtime_config_changes_json_sha256": (
                    file_sha256(
                        changes_path
                    )
                ),
            },
        })
        runtime_proof_path.write_text(
            json.dumps(
                runtime_proof,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )


        print()
        print(
            "===== ZERO-COMMAND SUMMARY ====="
        )

        for key, value in (
            summary.items()
        ):
            print(
                f"{key}={value}"
            )

        print()
        print(
            f"telemetry="
            f"{telemetry_csv}"
        )

        print(
            f"summary="
            f"{summary_path}"
        )

        print(
            f"runtime_changes="
            f"{changes_path}"
        )
        print(
            f"validation="
            f"{validation_path}"
        )
        print(
            f"runtime_proof="
            f"{runtime_proof_path}"
        )
        print(
            "analysis_script_sha256="
            f"{runtime_proof['analysis_script_sha256']}"
        )


        print()
        print(
            "ZERO_COMMAND_ROLLOUT=PASS"
        )

    finally:

        try:
            if (
                env is not None
                and hasattr(
                    env,
                    "simulator",
                )
                and hasattr(
                    env.simulator,
                    "close",
                )
            ):
                env.simulator.close()

        except Exception:
            traceback.print_exc()

        try:
            if simulation_app:
                eval_agent.close_simulation_app(
                    simulation_app
                )

        except Exception:
            traceback.print_exc()


if __name__ == "__main__":
    main()
