#!/usr/bin/env python3

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import importlib.util
import json
import math
import traceback
from pathlib import Path

import numpy as np
import onnxruntime
import torch


CONTROL_DT = 0.02

# 50 seconds total = 2500 control steps.
#
# All non-zero values are deliberately moderate relative to the
# verified training command range [-1, 1].
SEGMENTS = [
    {
        "name": "stand_initial",
        "steps": 200,
        "vx": 0.0,
        "vy": 0.0,
        "wz": 0.0,
    },
    {
        "name": "forward",
        "steps": 300,
        "vx": 0.5,
        "vy": 0.0,
        "wz": 0.0,
    },
    {
        "name": "stop_after_forward",
        "steps": 200,
        "vx": 0.0,
        "vy": 0.0,
        "wz": 0.0,
    },
    {
        "name": "lateral_positive",
        "steps": 300,
        "vx": 0.0,
        "vy": 0.4,
        "wz": 0.0,
    },
    {
        "name": "lateral_negative",
        "steps": 300,
        "vx": 0.0,
        "vy": -0.4,
        "wz": 0.0,
    },
    {
        "name": "yaw_positive",
        "steps": 300,
        "vx": 0.0,
        "vy": 0.0,
        "wz": 0.5,
    },
    {
        "name": "yaw_negative",
        "steps": 300,
        "vx": 0.0,
        "vy": 0.0,
        "wz": -0.5,
    },
    {
        "name": "mixed",
        "steps": 400,
        "vx": 0.4,
        "vy": 0.2,
        "wz": 0.3,
    },
    {
        "name": "stand_final",
        "steps": 200,
        "vx": 0.0,
        "vy": 0.0,
        "wz": 0.0,
    },
]

TOTAL_STEPS = sum(
    item["steps"]
    for item in SEGMENTS
)


def sha256(path):
    h = hashlib.sha256()

    with Path(path).open("rb") as f:
        for chunk in iter(
            lambda: f.read(
                1024 * 1024
            ),
            b"",
        ):
            h.update(chunk)

    return h.hexdigest()


def load_module(path, name):
    spec = (
        importlib.util
        .spec_from_file_location(
            name,
            path,
        )
    )

    if (
        spec is None
        or spec.loader is None
    ):
        raise RuntimeError(
            f"Cannot import {path}"
        )

    module = (
        importlib.util
        .module_from_spec(
            spec
        )
    )

    spec.loader.exec_module(
        module
    )

    return module


def build_schedule():
    result = []

    start = 0

    for item in SEGMENTS:

        end = (
            start
            + item["steps"]
        )

        result.append({
            **item,
            "start_step":
                start,
            "end_step":
                end,
            "start_time_s":
                start * CONTROL_DT,
            "end_time_s":
                end * CONTROL_DT,
        })

        start = end

    return result


SCHEDULE = build_schedule()


def command_at(step):
    if step < 0:
        step = 0

    if step >= TOTAL_STEPS:
        return {
            "name":
                "finished",
            "vx":
                0.0,
            "vy":
                0.0,
            "wz":
                0.0,
        }

    for item in SCHEDULE:
        if (
            item["start_step"]
            <= step
            < item["end_step"]
        ):
            return item

    raise RuntimeError(
        f"No command for step {step}"
    )


def resolve_locomotion_command_tensor(
    env,
):
    """
    Resolve the native 3-DoF locomotion command term used by the
    observation/reward system.

    Do not rely on MuJoCo's initial 9-element keyboard registry tensor:
    during manager setup the active locomotion evaluation interface is
    a [num_envs, 3] command tensor.
    """

    manager = getattr(
        env,
        "command_manager",
        None,
    )

    if manager is None:
        raise RuntimeError(
            "Environment has no command_manager"
        )

    terms = getattr(
        manager,
        "_term_instances",
        None,
    )

    if not isinstance(
        terms,
        dict,
    ):
        raise RuntimeError(
            "command_manager._term_instances unavailable"
        )

    candidates = []

    for term_name, term in terms.items():

        for attr in (
            "commands",
            "command",
        ):

            value = getattr(
                term,
                attr,
                None,
            )

            if (
                torch.is_tensor(value)
                and value.ndim == 2
                and value.shape[0]
                == env.num_envs
                and value.shape[1] == 3
            ):
                candidates.append(
                    (
                        term_name,
                        attr,
                        value,
                    )
                )

    preferred = [
        item
        for item in candidates
        if item[0]
        == "locomotion_command"
    ]

    if len(preferred) == 1:
        return preferred[0]

    if len(candidates) == 1:
        return candidates[0]

    description = [
        (
            name,
            attr,
            tuple(tensor.shape),
        )
        for name, attr, tensor
        in candidates
    ]

    raise RuntimeError(
        "Could not uniquely resolve native "
        "3-DoF locomotion command tensor. "
        f"candidates={description}"
    )


def set_command(
    env,
    *,
    vx,
    vy,
    wz,
):
    _, _, commands = (
        resolve_locomotion_command_tensor(
            env
        )
    )

    commands[:, 0] = float(vx)
    commands[:, 1] = float(vy)
    commands[:, 2] = float(wz)


def read_command(
    env,
):
    _, _, commands = (
        resolve_locomotion_command_tensor(
            env
        )
    )

    value = (
        commands
        .detach()
        .cpu()
        .numpy()
    )

    return (
        float(
            value[0, 0]
        ),
        float(
            value[0, 1]
        ),
        float(
            value[0, 2]
        ),
    )


def validate_command_observation_contract(
    env,
):
    """
    Functional proof of the command coordinates.

    Inject a distinctive probe into the native command term and then
    evaluate HoloSoma's own command observation functions. The rollout
    is allowed to continue only if vx/vy/wz propagate correctly.
    """

    from holosoma.managers.observation.terms.locomotion import (
        command_ang_vel,
        command_lin_vel,
    )

    name, attr, tensor = (
        resolve_locomotion_command_tensor(
            env
        )
    )

    original = (
        tensor.detach()
        .clone()
    )

    probe = (
        0.123,
        -0.234,
        0.345,
    )

    try:

        set_command(
            env,
            vx=probe[0],
            vy=probe[1],
            wz=probe[2],
        )

        stored = (
            read_command(
                env
            )
        )

        lin = (
            command_lin_vel(
                env
            )
            .detach()
            .cpu()
            .numpy()
            .reshape(-1)
        )

        ang = (
            command_ang_vel(
                env
            )
            .detach()
            .cpu()
            .numpy()
            .reshape(-1)
        )

        if (
            len(lin) < 2
            or not np.allclose(
                lin[:2],
                np.asarray(
                    probe[:2]
                ),
                atol=1e-7,
                rtol=0.0,
            )
        ):
            raise RuntimeError(
                "command_lin_vel observation does not "
                "match injected vx/vy. "
                f"probe={probe}, output={lin.tolist()}"
            )

        if not np.any(
            np.isclose(
                ang,
                probe[2],
                atol=1e-7,
                rtol=0.0,
            )
        ):
            raise RuntimeError(
                "command_ang_vel observation does not "
                "contain injected yaw-rate command. "
                f"probe={probe}, output={ang.tolist()}"
            )

        if not np.allclose(
            np.asarray(
                stored
            ),
            np.asarray(
                probe
            ),
            atol=1e-7,
            rtol=0.0,
        ):
            raise RuntimeError(
                "Native command tensor storage mismatch: "
                f"stored={stored}, probe={probe}"
            )

        sim_commands = getattr(
            env.simulator,
            "commands",
            None,
        )

        simulator_shape = (
            tuple(
                sim_commands.shape
            )
            if torch.is_tensor(
                sim_commands
            )
            else None
        )

        same_storage = False

        if (
            torch.is_tensor(
                sim_commands
            )
            and sim_commands.shape
            == tensor.shape
        ):
            try:
                same_storage = (
                    sim_commands.data_ptr()
                    == tensor.data_ptr()
                )
            except Exception:
                same_storage = False

        return {
            "term_name":
                name,

            "term_attribute":
                attr,

            "term_shape":
                tuple(
                    tensor.shape
                ),

            "simulator_commands_shape":
                simulator_shape,

            "simulator_and_term_same_storage":
                same_storage,

            "probe":
                probe,

            "stored_command":
                stored,

            "command_lin_vel_output":
                lin.tolist(),

            "command_ang_vel_output":
                ang.tolist(),
        }

    finally:

        tensor.copy_(
            original
        )


def actor_obs_array(obs):
    if torch.is_tensor(obs):
        array = (
            obs.detach()
            .cpu()
            .numpy()
        )

    elif isinstance(
        obs,
        np.ndarray,
    ):
        array = obs

    elif isinstance(
        obs,
        dict,
    ):
        array = (
            obs["actor_obs"]
            .detach()
            .cpu()
            .numpy()
            if torch.is_tensor(
                obs["actor_obs"]
            )
            else np.asarray(
                obs["actor_obs"]
            )
        )

    else:
        raise TypeError(
            f"Unsupported obs type: "
            f"{type(obs)}"
        )

    array = np.asarray(
        array,
        dtype=np.float32,
    )

    if array.ndim == 1:
        array = array[
            None,
            :
        ]

    if array.shape != (
        1,
        100,
    ):
        raise RuntimeError(
            "Unexpected actor_obs shape: "
            f"{array.shape}"
        )

    return np.ascontiguousarray(
        array
    )


class OnnxSequenceTelemetry:

    def __init__(
        self,
        *,
        stage6a,
        env,
        session,
        policy_name,
        checkpoint,
        output_csv,
    ):
        self.stage6a = (
            stage6a
        )

        self.env = env

        self.session = (
            session
        )

        self.policy_name = (
            policy_name
        )

        self.checkpoint = (
            checkpoint
        )

        self.output_csv = (
            output_csv
        )

        self.base = (
            stage6a
            .TelemetryCallback(
                env=env,
                policy_name=
                    policy_name,
                checkpoint=
                    checkpoint,
                output_csv=
                    output_csv,
            )
        )

        self.current_command = (
            command_at(0)
        )

        self.command_assertions = 0

        self.pt_shadow_max_abs = 0.0

    @property
    def rows(self):
        return self.base.rows

    def on_pre_evaluate_policy(
        self,
    ):
        self.base.on_pre_evaluate_policy()

        contract = (
            validate_command_observation_contract(
                self.env
            )
        )

        print()
        print(
            "===== RUNTIME COMMAND CONTRACT ====="
        )

        for key, value in (
            contract.items()
        ):
            print(
                f"{key}={value}"
            )

        print(
            "command_contract_validation=PASS"
        )

        first = command_at(
            0
        )

        set_command(
            self.env,
            vx=first["vx"],
            vy=first["vy"],
            wz=first["wz"],
        )

        self.current_command = (
            first
        )

        print(
            "action_source=ONNX"
        )

        print(
            "onnx_provider="
            + ",".join(
                self.session
                .get_providers()
            )
        )

        print(
            f"total_steps="
            f"{TOTAL_STEPS}"
        )

        print(
            f"duration_s="
            f"{TOTAL_STEPS * CONTROL_DT}"
        )

        print(
            "command_tensor_indices="
            "vx:0,vy:1,wz:2"
        )

        print(
            "command_interface="
            "COMMAND_MANAGER_LOCOMOTION_TERM"
        )

        print()
        print(
            "===== COMMAND SCHEDULE ====="
        )

        for item in SCHEDULE:
            print(
                f"{item['name']} | "
                f"steps="
                f"{item['start_step']}:"
                f"{item['end_step']} | "
                f"time="
                f"{item['start_time_s']:.2f}:"
                f"{item['end_time_s']:.2f}s | "
                f"vx={item['vx']} "
                f"vy={item['vy']} "
                f"wz={item['wz']}"
            )

    def on_pre_eval_env_step(
        self,
        actor_state,
    ):
        step = int(
            actor_state[
                "step"
            ]
        )

        expected = command_at(
            step
        )

        actual = read_command(
            self.env
        )

        target = (
            expected["vx"],
            expected["vy"],
            expected["wz"],
        )

        error = max(
            abs(
                actual[i]
                - target[i]
            )
            for i in range(3)
        )

        if error > 1e-6:
            raise RuntimeError(
                "Command persistence check failed "
                f"at step={step}: "
                f"expected={target}, "
                f"simulator={actual}. "
                "The command manager overwrote the "
                "deterministic command."
            )

        self.command_assertions += 1

        obs = actor_state[
            "obs"
        ]

        actor_obs = (
            actor_obs_array(
                obs
            )
        )

        outputs = (
            self.session.run(
                ["action"],
                {
                    "actor_obs":
                        actor_obs
                },
            )
        )

        onnx_action = np.asarray(
            outputs[0],
            dtype=np.float32,
        )

        if onnx_action.shape != (
            1,
            29,
        ):
            raise RuntimeError(
                "Unexpected ONNX action "
                f"shape={onnx_action.shape}"
            )

        # PT is retained only as a shadow computation performed
        # by evaluate_policy(). It is NOT sent to the environment.
        pt_shadow = (
            actor_state[
                "actions"
            ]
            .detach()
            .cpu()
            .numpy()
        )

        self.pt_shadow_max_abs = max(
            self.pt_shadow_max_abs,
            float(
                np.max(
                    np.abs(
                        onnx_action
                        - pt_shadow
                    )
                )
            ),
        )

        # Critical operation:
        # replace the action before BaseTask.step reads
        # actor_state["actions"].
        actor_state[
            "actions"
        ] = torch.as_tensor(
            onnx_action,
            dtype=
                actor_state[
                    "actions"
                ].dtype,
            device=
                actor_state[
                    "actions"
                ].device,
        )

        self.current_command = (
            expected
        )

        # Stage the command required by the observation returned
        # from this environment step, which becomes the next
        # policy input.
        next_command = command_at(
            step + 1
        )

        set_command(
            self.env,
            vx=
                next_command[
                    "vx"
                ],
            vy=
                next_command[
                    "vy"
                ],
            wz=
                next_command[
                    "wz"
                ],
        )

        return actor_state

    def on_post_eval_env_step(
        self,
        actor_state,
    ):
        result = (
            self.base
            .on_post_eval_env_step(
                actor_state
            )
        )

        if not self.rows:
            raise RuntimeError(
                "Base telemetry did not "
                "append a row"
            )

        row = self.rows[
            -1
        ]

        command = (
            self.current_command
        )

        row["segment"] = (
            command["name"]
        )

        row["cmd_vx"] = float(
            command["vx"]
        )

        row["cmd_vy"] = float(
            command["vy"]
        )

        row["cmd_wz"] = float(
            command["wz"]
        )

        row["error_vx"] = (
            float(
                command["vx"]
            )
            - float(
                row[
                    "actual_vx"
                ]
            )
        )

        row["error_vy"] = (
            float(
                command["vy"]
            )
            - float(
                row[
                    "actual_vy"
                ]
            )
        )

        row["error_wz"] = (
            float(
                command["wz"]
            )
            - float(
                row[
                    "actual_wz"
                ]
            )
        )

        row[
            "action_source"
        ] = "onnx"

        return result

    def on_post_evaluate_policy(
        self,
    ):
        self.base.on_post_evaluate_policy()

        if (
            len(self.rows)
            != TOTAL_STEPS
        ):
            raise RuntimeError(
                "Expected "
                f"{TOTAL_STEPS} telemetry rows; "
                f"got {len(self.rows)}"
            )

        if (
            self.command_assertions
            != TOTAL_STEPS
        ):
            raise RuntimeError(
                "Command persistence was not "
                "verified on every step"
            )

        print(
            "command_persistence_checks="
            f"{self.command_assertions}"
        )

        print(
            "pt_shadow_max_abs_difference="
            f"{self.pt_shadow_max_abs}"
        )


def rms(values):
    values = np.asarray(
        values,
        dtype=float,
    )

    if not len(values):
        return None

    return float(
        np.sqrt(
            np.mean(
                np.square(
                    values
                )
            )
        )
    )


def mean_abs(values):
    values = np.asarray(
        values,
        dtype=float,
    )

    if not len(values):
        return None

    return float(
        np.mean(
            np.abs(
                values
            )
        )
    )


def summarize_csv(
    csv_path,
    summary_path,
):
    with Path(
        csv_path
    ).open(
        newline="",
        encoding="utf-8",
    ) as f:
        rows = list(
            csv.DictReader(f)
        )

    by_segment = {}

    for row in rows:
        by_segment.setdefault(
            row["segment"],
            [],
        ).append(
            row
        )

    summary = {
        "rows":
            len(rows),

        "control_dt":
            CONTROL_DT,

        "duration_s":
            len(rows)
            * CONTROL_DT,

        "fall_or_reset_count":
            sum(
                int(
                    float(
                        row[
                            "fall_flag"
                        ]
                    )
                )
                for row in rows
            ),

        "segments":
            {},
    }

    for item in SCHEDULE:

        name = item[
            "name"
        ]

        segment_rows = (
            by_segment.get(
                name,
                [],
            )
        )

        def vals(column):
            return np.asarray(
                [
                    float(
                        row[column]
                    )
                    for row
                    in segment_rows
                    if math.isfinite(
                        float(
                            row[column]
                        )
                    )
                ],
                dtype=float,
            )

        ex = vals(
            "error_vx"
        )

        ey = vals(
            "error_vy"
        )

        ew = vals(
            "error_wz"
        )

        vx = vals(
            "actual_vx"
        )

        vy = vals(
            "actual_vy"
        )

        wz = vals(
            "actual_wz"
        )

        roll = vals(
            "base_roll"
        )

        pitch = vals(
            "base_pitch"
        )

        height = vals(
            "base_height"
        )

        stance = vals(
            "foot_lateral_separation"
        )

        actions = []

        for row in segment_rows:

            values = [
                float(
                    row[
                        f"action_{i}"
                    ]
                )
                for i in range(
                    29
                )
            ]

            if all(
                math.isfinite(v)
                for v in values
            ):
                actions.append(
                    values
                )

        actions = np.asarray(
            actions,
            dtype=float,
        )

        n_ss = min(
            len(segment_rows),
            int(
                round(
                    2.0
                    / CONTROL_DT
                )
            ),
        )

        ss_rows = (
            segment_rows[
                -n_ss:
            ]
            if n_ss
            else []
        )

        def ss_vals(
            column,
        ):
            return np.asarray(
                [
                    float(
                        row[column]
                    )
                    for row
                    in ss_rows
                ],
                dtype=float,
            )

        record = {
            "steps":
                len(
                    segment_rows
                ),

            "duration_s":
                len(
                    segment_rows
                )
                * CONTROL_DT,

            "command": {
                "vx":
                    item["vx"],
                "vy":
                    item["vy"],
                "wz":
                    item["wz"],
            },

            "vx_rmse":
                rms(ex),

            "vy_rmse":
                rms(ey),

            "wz_rmse":
                rms(ew),

            "vx_mae":
                mean_abs(ex),

            "vy_mae":
                mean_abs(ey),

            "wz_mae":
                mean_abs(ew),

            "vx_iae":
                float(
                    np.sum(
                        np.abs(ex)
                    )
                    * CONTROL_DT
                ),

            "vy_iae":
                float(
                    np.sum(
                        np.abs(ey)
                    )
                    * CONTROL_DT
                ),

            "wz_iae":
                float(
                    np.sum(
                        np.abs(ew)
                    )
                    * CONTROL_DT
                ),

            "vx_ise":
                float(
                    np.sum(
                        ex * ex
                    )
                    * CONTROL_DT
                ),

            "vy_ise":
                float(
                    np.sum(
                        ey * ey
                    )
                    * CONTROL_DT
                ),

            "wz_ise":
                float(
                    np.sum(
                        ew * ew
                    )
                    * CONTROL_DT
                ),

            "steady_state_vx_mean":
                (
                    float(
                        np.mean(
                            ss_vals(
                                "actual_vx"
                            )
                        )
                    )
                    if ss_rows
                    else None
                ),

            "steady_state_vy_mean":
                (
                    float(
                        np.mean(
                            ss_vals(
                                "actual_vy"
                            )
                        )
                    )
                    if ss_rows
                    else None
                ),

            "steady_state_wz_mean":
                (
                    float(
                        np.mean(
                            ss_vals(
                                "actual_wz"
                            )
                        )
                    )
                    if ss_rows
                    else None
                ),

            "roll_rms":
                rms(
                    roll
                ),

            "pitch_rms":
                rms(
                    pitch
                ),

            "base_height_std":
                (
                    float(
                        np.std(
                            height
                        )
                    )
                    if len(
                        height
                    )
                    else None
                ),

            "stance_mean":
                (
                    float(
                        np.mean(
                            stance
                        )
                    )
                    if len(
                        stance
                    )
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
                    if len(
                        stance
                    )
                    else None
                ),
        }

        if actions.size:

            record[
                "action_rms"
            ] = rms(
                actions
            )

            record[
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

                d = np.diff(
                    actions,
                    axis=0,
                )

                record[
                    "action_rate_rms_per_step"
                ] = rms(
                    d
                )

                record[
                    "action_total_variation"
                ] = float(
                    np.sum(
                        np.linalg.norm(
                            d,
                            axis=1,
                        )
                    )
                )

        summary[
            "segments"
        ][
            name
        ] = record

    Path(
        summary_path
    ).write_text(
        json.dumps(
            summary,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    return summary


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--checkpoint",
        required=True,
        type=Path,
    )

    parser.add_argument(
        "--onnx",
        required=True,
        type=Path,
    )

    parser.add_argument(
        "--stage6a",
        required=True,
        type=Path,
    )

    parser.add_argument(
        "--stage6b",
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

    onnx_path = (
        args.onnx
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

    stage6a = load_module(
        args.stage6a.resolve(),
        "holohi_stage6a",
    )

    stage6b = load_module(
        args.stage6b.resolve(),
        "holohi_stage6b",
    )

    print(
        "===== PROVENANCE ====="
    )

    print(
        f"policy="
        f"{args.policy_name}"
    )

    print(
        f"checkpoint_sha256="
        f"{sha256(checkpoint)}"
    )

    print(
        f"onnx_sha256="
        f"{sha256(onnx_path)}"
    )

    print(
        f"stage6a_sha256="
        f"{sha256(args.stage6a)}"
    )

    print(
        f"stage6b_sha256="
        f"{sha256(args.stage6b)}"
    )

    from holosoma.utils.eval_utils import (
        _load_config_from_checkpoint,
    )

    saved_config, _ = (
        _load_config_from_checkpoint(
            checkpoint
        )
    )

    config = copy.deepcopy(
        saved_config.get_eval_config()
    )

    stage6a.patch_config(
        config,
        TOTAL_STEPS,
        args.seed,
    )

    nominal_result = (
        stage6a
        .configure_nominal_evaluation(
            config
        )
    )

    print()
    print(
        "===== NOMINAL CONFIG ====="
    )

    print(
        f"{nominal_result}"
    )

    from holosoma.utils.helpers import (
        get_class,
    )

    from holosoma.utils.sim_utils import (
        close_simulation_app,
        setup_simulation_environment,
    )

    env = None
    simulation_app = None

    try:

        env, device, simulation_app = (
            setup_simulation_environment(
                config
            )
        )

        runtime_compat = (
            stage6b
            .install_disabled_randomization_runtime_compat(
                env
            )
        )

        print()
        print(
            "===== RUNTIME COMPAT ====="
        )

        print(
            "randomize_ctrl_delay="
            f"{env._randomize_ctrl_delay}"
        )

        print(
            "runtime_compat_keys="
            + ",".join(
                runtime_compat.keys()
            )
        )

        algo_class = get_class(
            config.algo._target_
        )

        log_dir = (
            out
            / (
                args.policy_name
                + "_native_shell"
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

        session = (
            onnxruntime
            .InferenceSession(
                str(
                    onnx_path
                )
            )
        )

        telemetry_path = (
            out
            / (
                args.policy_name
                + "_onnx_sequence_telemetry.csv"
            )
        )

        callback = (
            OnnxSequenceTelemetry(
                stage6a=
                    stage6a,
                env=
                    env,
                session=
                    session,
                policy_name=
                    args.policy_name,
                checkpoint=
                    args.checkpoint_label,
                output_csv=
                    telemetry_path,
            )
        )

        algo.eval_callbacks = [
            callback
        ]

        print()
        print(
            "===== START ONNX CLOSED-LOOP SEQUENCE ====="
        )

        algo.evaluate_policy(
            max_eval_steps=
                TOTAL_STEPS
        )

        summary_path = (
            out
            / (
                args.policy_name
                + "_onnx_sequence_summary.json"
            )
        )

        summary = summarize_csv(
            telemetry_path,
            summary_path,
        )

        print()
        print(
            "===== SEQUENCE SUMMARY ====="
        )

        print(
            f"rows="
            f"{summary['rows']}"
        )

        print(
            f"duration_s="
            f"{summary['duration_s']}"
        )

        print(
            "fall_or_reset_count="
            f"{summary['fall_or_reset_count']}"
        )

        for name, record in (
            summary[
                "segments"
            ].items()
        ):

            print(
                f"{name} | "
                f"vx_rmse="
                f"{record['vx_rmse']:.6f} | "
                f"vy_rmse="
                f"{record['vy_rmse']:.6f} | "
                f"wz_rmse="
                f"{record['wz_rmse']:.6f} | "
                f"roll_rms="
                f"{record['roll_rms']:.6f} | "
                f"pitch_rms="
                f"{record['pitch_rms']:.6f}"
            )

        print()
        print(
            f"telemetry="
            f"{telemetry_path}"
        )

        print(
            f"summary="
            f"{summary_path}"
        )

        print(
            "ONNX_SEQUENCE_ROLLOUT=PASS"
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
                close_simulation_app(
                    simulation_app
                )

        except Exception:
            traceback.print_exc()


if __name__ == "__main__":
    main()
