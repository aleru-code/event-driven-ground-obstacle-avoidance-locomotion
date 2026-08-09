#!/usr/bin/env python3
"""Print the active source defaults for the G1 29-DoF FastSAC rewards."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
HOLOSOMA_SOURCE = REPO_ROOT / "src" / "holosoma"
TRAINING_PYTHON = REPO_ROOT / ".venv" / "hsmujoco" / "bin" / "python"

# Always use this checkout's canonical interpreter when it is available.
# This makes the result independent of the current directory and environment.
if (
    TRAINING_PYTHON.is_file()
    and Path(sys.prefix).resolve() != TRAINING_PYTHON.parent.parent.resolve()
):
    os.execv(
        str(TRAINING_PYTHON),
        [str(TRAINING_PYTHON), str(Path(__file__).resolve()), *sys.argv[1:]],
    )

# Allow the script to resolve this checkout even when HoloSoma is not installed
# as an editable package in the currently selected Python environment.
sys.path.insert(0, str(HOLOSOMA_SOURCE))


def main() -> None:
    try:
        from holosoma.config_values.loco.g1.reward import (
            g1_29dof_loco_fast_sac,
        )
    except ModuleNotFoundError as error:
        raise SystemExit(
            "Could not import the HoloSoma configuration. Run this script with:\n"
            f"  {TRAINING_PYTHON} {Path(__file__).resolve()}"
        ) from error

    reward = g1_29dof_loco_fast_sac
    pose_term = reward.terms["pose"]
    pose_weights = pose_term.params["pose_weights"]

    print("reward_config=g1_29dof_loco_fast_sac")
    print("source=src/holosoma/holosoma/config_values/loco/g1/reward.py")
    print()
    print("reward_term_weights:")
    for name, term in reward.terms.items():
        print(f"  {name}={term.weight}")

    print()
    print(f"pose_weights={json.dumps(pose_weights)}")
    print(f"left_hip_roll_pose_weight={pose_weights[1]}")
    print(f"right_hip_roll_pose_weight={pose_weights[7]}")

    print()
    print("comparison_values:")
    print(f"  tracking_lin_vel_weight={reward.terms['tracking_lin_vel'].weight}")
    print(f"  left_hip_roll_pose_weight={pose_weights[1]}")
    print(f"  right_hip_roll_pose_weight={pose_weights[7]}")
    print()
    print("Note: CLI overrides are recorded in each run's holosoma_config.yaml.")


if __name__ == "__main__":
    main()
