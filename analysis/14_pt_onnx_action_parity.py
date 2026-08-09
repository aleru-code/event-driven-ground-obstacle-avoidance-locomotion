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


MAX_ABS_TOL = 1.0e-4
RMSE_TOL = 2.0e-5


def sha256(path: Path) -> str:
    h = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(chunk)

    return h.hexdigest()


def tensor_to_numpy(value):
    if torch.is_tensor(value):
        return (
            value
            .detach()
            .cpu()
            .numpy()
        )

    if isinstance(value, np.ndarray):
        return value

    return np.asarray(value)


def load_stage6a_helper(path: Path):
    spec = importlib.util.spec_from_file_location(
        "holohi_stage6a_frozen",
        path,
    )

    if spec is None or spec.loader is None:
        raise RuntimeError(
            f"Could not import Stage 6A helper: {path}"
        )

    module = importlib.util.module_from_spec(
        spec
    )

    spec.loader.exec_module(
        module
    )

    required = [
        "patch_config",
        "configure_nominal_evaluation",
        "zero_commands",
    ]

    missing = [
        name
        for name in required
        if not hasattr(
            module,
            name,
        )
    ]

    if missing:
        raise RuntimeError(
            "Frozen Stage 6A script does not expose "
            "required helper(s): "
            + ", ".join(missing)
        )

    return module


def install_disabled_randomization_runtime_compat(env):
    """
    Initialize deterministic runtime state normally created by
    randomization setup hooks.

    The nominal evaluation intentionally removes randomization
    setup/reset/step terms. Some action-manager code nevertheless
    expects several state attributes to exist.

    These defaults do NOT re-enable randomization.
    """

    changes = {}

    num_envs = int(
        getattr(
            env,
            "num_envs",
            1,
        )
    )

    num_dof = int(
        getattr(
            env,
            "num_dof",
            29,
        )
    )

    device = getattr(
        env,
        "device",
        "cpu",
    )

    def install(
        name,
        value,
    ):
        if hasattr(
            env,
            name,
        ):
            changes[name] = {
                "status":
                    "already_present",

                "value":
                    repr(
                        getattr(
                            env,
                            name,
                        )
                    ),
            }

            return

        try:
            object.__setattr__(
                env,
                name,
                value,
            )
        except Exception:
            setattr(
                env,
                name,
                value,
            )

        changes[name] = {
            "status":
                "installed",

            "value":
                repr(value),
        }

    # --------------------------------------------------------
    # Control-delay randomization compatibility.
    #
    # JointPositionActionTerm.reset() accesses
    # env._randomize_ctrl_delay directly instead of getattr().
    # False is the correct nominal deterministic state.
    # --------------------------------------------------------

    install(
        "_randomize_ctrl_delay",
        False,
    )

    install(
        "_ctrl_delay_step_range",
        (0, 0),
    )

    install(
        "action_delay_idx",
        torch.zeros(
            num_envs,
            dtype=torch.long,
            device=device,
        ),
    )

    # --------------------------------------------------------
    # Residual-force / torque-randomization compatibility.
    # Keep disabled.
    # --------------------------------------------------------

    install(
        "_pending_torque_rfi",
        (
            False,
            0.0,
        ),
    )

    # --------------------------------------------------------
    # DOF-position-bias compatibility.
    # A zero bias is the deterministic nominal equivalent of
    # disabling this randomizer.
    # --------------------------------------------------------

    zero_bias = torch.zeros(
        num_envs,
        num_dof,
        device=device,
        dtype=torch.float32,
    )

    install(
        "dof_pos_bias",
        zero_bias,
    )

    install(
        "_dof_pos_bias",
        zero_bias.clone(),
    )

    # --------------------------------------------------------
    # Hard validation of the property that caused this failure.
    # --------------------------------------------------------

    if (
        getattr(
            env,
            "_randomize_ctrl_delay",
        )
        is not False
    ):
        raise RuntimeError(
            "_randomize_ctrl_delay must be False "
            "for nominal evaluation"
        )

    return changes



class ParityCallback:

    def __init__(
        self,
        *,
        env,
        session,
        policy_name,
        checkpoint_label,
        output_csv,
    ):
        self.env = env
        self.session = session
        self.policy_name = policy_name
        self.checkpoint_label = checkpoint_label
        self.output_csv = output_csv

        self.input_meta = list(
            session.get_inputs()
        )

        self.output_meta = list(
            session.get_outputs()
        )

        self.rows = []

        self.per_dof_max = np.zeros(
            29,
            dtype=np.float64,
        )

        self.nan_count_pt = 0
        self.nan_count_onnx = 0
        self.inf_count_pt = 0
        self.inf_count_onnx = 0

        self.reset_count = 0

        self.helper = None

    def attach_helper(
        self,
        helper,
    ):
        self.helper = helper

    def on_pre_evaluate_policy(
        self,
    ):
        if self.helper is None:
            raise RuntimeError(
                "Stage 6A helper not attached"
            )

        self.helper.zero_commands(
            self.env
        )

        print(
            "onnx_providers="
            + ",".join(
                self.session.get_providers()
            )
        )

        print(
            "onnx_inputs="
            + ",".join(
                meta.name
                for meta
                in self.input_meta
            )
        )

        print(
            "onnx_outputs="
            + ",".join(
                meta.name
                for meta
                in self.output_meta
            )
        )

    def _extract_actor_obs_array(
        self,
        obs,
    ):
        """
        Return the raw actor observation presented by the FastSAC
        evaluation environment.

        HoloSoma's FastSAC evaluation wrapper currently returns the
        actor observation directly as a Tensor, while some other
        interfaces expose {"actor_obs": tensor}. Support both without
        altering values.
        """

        if torch.is_tensor(obs) or isinstance(
            obs,
            np.ndarray,
        ):
            value = obs

        elif isinstance(
            obs,
            dict,
        ):
            if "actor_obs" not in obs:
                raise KeyError(
                    "Observation dictionary has no 'actor_obs'. "
                    f"Available keys={list(obs.keys())}"
                )

            value = obs[
                "actor_obs"
            ]

        else:
            raise TypeError(
                "Unsupported actor observation representation: "
                f"{type(obs)}"
            )

        array = tensor_to_numpy(
            value
        )

        if array.dtype != np.float32:
            array = array.astype(
                np.float32,
                copy=False,
            )

        if array.ndim == 1:
            array = array[
                None,
                :
            ]

        if array.ndim != 2:
            raise RuntimeError(
                "Expected actor observation rank 2 after batch "
                f"normalization; got shape={array.shape}"
            )

        return np.ascontiguousarray(
            array
        )

    def _make_onnx_feed(
        self,
        obs,
    ):
        actor_obs = (
            self._extract_actor_obs_array(
                obs
            )
        )

        feed = {}

        for meta in self.input_meta:

            if meta.name != "actor_obs":
                raise KeyError(
                    "Unexpected ONNX input for locomotion policy: "
                    f"{meta.name!r}. Expected only 'actor_obs'."
                )

            feed[
                meta.name
            ] = actor_obs

        return feed

    def on_pre_eval_env_step(
        self,
        actor_state,
    ):
        # Preserve the same zero-command condition used by Stage 6A.
        self.helper.zero_commands(
            self.env
        )

        obs = actor_state[
            "obs"
        ]

        if not self.rows:
            actor_obs_debug = (
                self._extract_actor_obs_array(
                    obs
                )
            )

            print(
                "actor_state_obs_type="
                f"{type(obs)}"
            )

            print(
                "actor_obs_shape="
                f"{actor_obs_debug.shape}"
            )

            print(
                "actor_obs_dtype="
                f"{actor_obs_debug.dtype}"
            )

        pt_action = tensor_to_numpy(
            actor_state[
                "actions"
            ]
        ).astype(
            np.float64,
            copy=False,
        )

        feed = self._make_onnx_feed(
            obs
        )

        outputs = self.session.run(
            [
                meta.name
                for meta
                in self.output_meta
            ],
            feed,
        )

        if len(outputs) < 1:
            raise RuntimeError(
                "ONNX session returned no outputs"
            )

        onnx_action = np.asarray(
            outputs[0],
            dtype=np.float64,
        )

        if pt_action.ndim == 2:
            pt_action = pt_action[0]

        if onnx_action.ndim == 2:
            onnx_action = onnx_action[0]

        pt_action = np.ravel(
            pt_action
        )

        onnx_action = np.ravel(
            onnx_action
        )

        if pt_action.shape != (
            29,
        ):
            raise RuntimeError(
                "Unexpected PT action shape: "
                f"{pt_action.shape}"
            )

        if onnx_action.shape != (
            29,
        ):
            raise RuntimeError(
                "Unexpected ONNX action shape: "
                f"{onnx_action.shape}"
            )

        self.nan_count_pt += int(
            np.isnan(
                pt_action
            ).sum()
        )

        self.nan_count_onnx += int(
            np.isnan(
                onnx_action
            ).sum()
        )

        self.inf_count_pt += int(
            np.isinf(
                pt_action
            ).sum()
        )

        self.inf_count_onnx += int(
            np.isinf(
                onnx_action
            ).sum()
        )

        diff = (
            onnx_action
            - pt_action
        )

        abs_diff = np.abs(
            diff
        )

        self.per_dof_max = np.maximum(
            self.per_dof_max,
            abs_diff,
        )

        actor_obs = (
            self._extract_actor_obs_array(
                obs
            )
        )

        obs_sha = hashlib.sha256(
            actor_obs.tobytes()
        ).hexdigest()

        step = int(
            actor_state[
                "step"
            ]
        )

        row = {
            "control_step":
                step,

            "policy_name":
                self.policy_name,

            "checkpoint":
                self.checkpoint_label,

            "actor_obs_sha256":
                obs_sha,

            "step_max_abs_error":
                float(
                    abs_diff.max()
                ),

            "step_mean_abs_error":
                float(
                    abs_diff.mean()
                ),

            "step_rmse":
                float(
                    np.sqrt(
                        np.mean(
                            np.square(
                                diff
                            )
                        )
                    )
                ),
        }

        for i in range(
            29
        ):
            row[
                f"pt_action_{i}"
            ] = float(
                pt_action[i]
            )

            row[
                f"onnx_action_{i}"
            ] = float(
                onnx_action[i]
            )

            row[
                f"abs_error_{i}"
            ] = float(
                abs_diff[i]
            )

        self.rows.append(
            row
        )

        return actor_state

    def on_post_eval_env_step(
        self,
        actor_state,
    ):
        reset_buf = getattr(
            self.env,
            "reset_buf",
            None,
        )

        if reset_buf is not None:
            reset_np = tensor_to_numpy(
                reset_buf
            )

            if (
                reset_np.size
                and bool(
                    reset_np.flat[0]
                )
            ):
                self.reset_count += 1

        return actor_state

    def on_post_evaluate_policy(
        self,
    ):
        if not self.rows:
            raise RuntimeError(
                "No parity samples were captured"
            )

        fieldnames = list(
            self.rows[0].keys()
        )

        with self.output_csv.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as f:
            writer = csv.DictWriter(
                f,
                fieldnames=fieldnames,
            )

            writer.writeheader()

            writer.writerows(
                self.rows
            )


def summarize(
    *,
    csv_path,
    callback,
    checkpoint,
    onnx_path,
    stage6a_path,
    summary_path,
):
    with csv_path.open(
        newline="",
        encoding="utf-8",
    ) as f:
        rows = list(
            csv.DictReader(f)
        )

    all_abs = []
    all_signed = []

    worst_step = None
    worst_dof = None
    worst_error = -1.0

    for row in rows:

        for i in range(
            29
        ):
            pt = float(
                row[
                    f"pt_action_{i}"
                ]
            )

            onnx = float(
                row[
                    f"onnx_action_{i}"
                ]
            )

            error = (
                onnx - pt
            )

            abs_error = abs(
                error
            )

            all_signed.append(
                error
            )

            all_abs.append(
                abs_error
            )

            if (
                abs_error
                > worst_error
            ):
                worst_error = (
                    abs_error
                )

                worst_step = int(
                    row[
                        "control_step"
                    ]
                )

                worst_dof = i

    signed = np.asarray(
        all_signed,
        dtype=np.float64,
    )

    absolute = np.asarray(
        all_abs,
        dtype=np.float64,
    )

    max_abs = float(
        absolute.max()
    )

    mean_abs = float(
        absolute.mean()
    )

    rmse = float(
        np.sqrt(
            np.mean(
                np.square(
                    signed
                )
            )
        )
    )

    finite_ok = (
        callback.nan_count_pt == 0
        and callback.nan_count_onnx == 0
        and callback.inf_count_pt == 0
        and callback.inf_count_onnx == 0
    )

    parity_pass = (
        len(rows) == 500
        and finite_ok
        and max_abs <= MAX_ABS_TOL
        and rmse <= RMSE_TOL
    )

    summary = {
        "samples":
            len(rows),

        "action_dimensions":
            29,

        "scalar_action_comparisons":
            len(rows) * 29,

        "pt_checkpoint":
            str(checkpoint),

        "pt_sha256":
            sha256(
                checkpoint
            ),

        "onnx_model":
            str(onnx_path),

        "onnx_sha256":
            sha256(
                onnx_path
            ),

        "stage6a_helper":
            str(stage6a_path),

        "stage6a_helper_sha256":
            sha256(
                stage6a_path
            ),

        "onnx_providers":
            callback.session.get_providers(),

        "onnx_input_names":
            [
                item.name
                for item
                in callback.input_meta
            ],

        "onnx_output_names":
            [
                item.name
                for item
                in callback.output_meta
            ],

        "max_abs_error":
            max_abs,

        "mean_abs_error":
            mean_abs,

        "rmse":
            rmse,

        "worst_control_step":
            worst_step,

        "worst_dof_index":
            worst_dof,

        "per_dof_max_abs_error":
            [
                float(x)
                for x
                in callback.per_dof_max
            ],

        "pt_nan_count":
            callback.nan_count_pt,

        "onnx_nan_count":
            callback.nan_count_onnx,

        "pt_inf_count":
            callback.inf_count_pt,

        "onnx_inf_count":
            callback.inf_count_onnx,

        "reset_count":
            callback.reset_count,

        "max_abs_tolerance":
            MAX_ABS_TOL,

        "rmse_tolerance":
            RMSE_TOL,

        "parity_pass":
            parity_pass,
    }

    summary_path.write_text(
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
        "--stage6a-helper",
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

    onnx_path = (
        args.onnx
        .resolve()
    )

    stage6a_path = (
        args.stage6a_helper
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

    for path in (
        checkpoint,
        onnx_path,
        stage6a_path,
    ):
        if not path.is_file():
            raise FileNotFoundError(
                path
            )

    helper = load_stage6a_helper(
        stage6a_path
    )

    print(
        "===== MODEL PROVENANCE ====="
    )

    print(
        f"policy_name="
        f"{args.policy_name}"
    )

    print(
        f"pt={checkpoint}"
    )

    print(
        f"pt_sha256="
        f"{sha256(checkpoint)}"
    )

    print(
        f"onnx={onnx_path}"
    )

    print(
        f"onnx_sha256="
        f"{sha256(onnx_path)}"
    )

    print(
        f"stage6a_helper_sha256="
        f"{sha256(stage6a_path)}"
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

    helper.patch_config(
        config,
        args.steps,
        args.seed,
    )

    nominal_result = (
        helper
        .configure_nominal_evaluation(
            config
        )
    )

    print()
    print(
        "===== NOMINAL CONFIG REUSED ====="
    )

    print(
        f"configure_nominal_result="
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
            install_disabled_randomization_runtime_compat(
                env
            )
        )

        print()
        print(
            "===== DISABLED-RANDOMIZATION RUNTIME COMPAT ====="
        )

        for name, record in (
            runtime_compat.items()
        ):
            print(
                f"{name} | "
                f"{record['status']} | "
                f"{record['value']}"
            )

        print(
            "randomize_ctrl_delay="
            f"{env._randomize_ctrl_delay}"
        )

        print(
            "randomization_runtime_compat=PASS"
        )

        algo_class = get_class(
            config.algo._target_
        )

        log_dir = (
            out
            / (
                args.policy_name
                + "_native_pt_eval"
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

        # Match holosoma_inference BasePolicy.setup_policy():
        # use ONNX Runtime's normal provider selection.
        session = (
            onnxruntime
            .InferenceSession(
                str(
                    onnx_path
                )
            )
        )

        parity_csv = (
            out
            / (
                args.policy_name
                + "_pt_onnx_parity.csv"
            )
        )

        callback = ParityCallback(
            env=env,
            session=session,
            policy_name=
                args.policy_name,
            checkpoint_label=
                args.checkpoint_label,
            output_csv=
                parity_csv,
        )

        callback.attach_helper(
            helper
        )

        algo.eval_callbacks = [
            callback
        ]

        print()
        print(
            "===== START SAME-INPUT PARITY ROLLOUT ====="
        )

        algo.evaluate_policy(
            max_eval_steps=
                args.steps
        )

        summary_path = (
            out
            / (
                args.policy_name
                + "_pt_onnx_parity_summary.json"
            )
        )

        summary = summarize(
            csv_path=
                parity_csv,
            callback=
                callback,
            checkpoint=
                checkpoint,
            onnx_path=
                onnx_path,
            stage6a_path=
                stage6a_path,
            summary_path=
                summary_path,
        )

        print()
        print(
            "===== PARITY SUMMARY ====="
        )

        for key in (
            "samples",
            "action_dimensions",
            "scalar_action_comparisons",
            "max_abs_error",
            "mean_abs_error",
            "rmse",
            "worst_control_step",
            "worst_dof_index",
            "pt_nan_count",
            "onnx_nan_count",
            "pt_inf_count",
            "onnx_inf_count",
            "reset_count",
            "max_abs_tolerance",
            "rmse_tolerance",
            "parity_pass",
        ):
            print(
                f"{key}="
                f"{summary[key]}"
            )

        print(
            "per_dof_max_abs_error="
            + json.dumps(
                summary[
                    "per_dof_max_abs_error"
                ]
            )
        )

        print()
        print(
            f"parity_csv="
            f"{parity_csv}"
        )

        print(
            f"summary_json="
            f"{summary_path}"
        )

        if summary[
            "parity_pass"
        ]:
            print(
                "PT_ONNX_ACTION_PARITY=PASS"
            )
        else:
            print(
                "PT_ONNX_ACTION_PARITY=FAIL"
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
