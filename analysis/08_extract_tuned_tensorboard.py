#!/usr/bin/env python3

"""
HOLOHI Stage 3

Build the Tuned HoloSoma 5k -> 80k canonical dataset directly
from TensorBoard, using the same representation and statistics
used for the Original TensorBoard extraction.

Branches:

    initial tuned branch: iteration <= 30000
    resume30k branch:     30000 < iteration <= 50000
    resume50k branch:     50000 < iteration <= 80000

Outputs weighted Episode terms AND RawEpisode terms.

The script also cross-checks the new TensorBoard checkpoint
summary against the earlier console-derived tuned summary.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics

from pathlib import Path


TAGS = {
    "mean_reward":
        "Train/mean_reward",

    "mean_episode_length":
        "Train/mean_episode_length",

    "env_average_episode_length":
        "Env/average_episode_length",

    "tracking_lin_vel":
        "Episode/rew_tracking_lin_vel",

    "tracking_ang_vel":
        "Episode/rew_tracking_ang_vel",

    "penalty_ang_vel_xy":
        "Episode/rew_penalty_ang_vel_xy",

    "penalty_orientation":
        "Episode/rew_penalty_orientation",

    "penalty_action_rate":
        "Episode/rew_penalty_action_rate",

    "feet_phase":
        "Episode/rew_feet_phase",

    "pose":
        "Episode/rew_pose",

    "penalty_close_feet_xy":
        "Episode/rew_penalty_close_feet_xy",

    "penalty_feet_ori":
        "Episode/rew_penalty_feet_ori",

    "alive":
        "Episode/rew_alive",

    "actor_loss":
        "Loss/actor_loss",

    "qf_loss":
        "Loss/qf_loss",

    "qf_max":
        "Loss/qf_max",

    "qf_min":
        "Loss/qf_min",

    "alpha_loss":
        "Loss/alpha_loss",

    "alpha_value":
        "Loss/alpha_value",

    "policy_entropy":
        "Loss/policy_entropy",

    "action_std":
        "Loss/action_std",

    "env_rewards":
        "Loss/env_rewards",

    "action_clip_frac":
        "Env/action_clip_frac",

    "penalty_scale":
        "Env/penalty_scale",
}


RAW_TAGS = {
    "raw_tracking_lin_vel":
        "RawEpisode/raw_rew_tracking_lin_vel",

    "raw_tracking_ang_vel":
        "RawEpisode/raw_rew_tracking_ang_vel",

    "raw_penalty_ang_vel_xy":
        "RawEpisode/raw_rew_penalty_ang_vel_xy",

    "raw_penalty_orientation":
        "RawEpisode/raw_rew_penalty_orientation",

    "raw_penalty_action_rate":
        "RawEpisode/raw_rew_penalty_action_rate",

    "raw_feet_phase":
        "RawEpisode/raw_rew_feet_phase",

    "raw_pose":
        "RawEpisode/raw_rew_pose",

    "raw_penalty_close_feet_xy":
        "RawEpisode/raw_rew_penalty_close_feet_xy",

    "raw_penalty_feet_ori":
        "RawEpisode/raw_rew_penalty_feet_ori",

    "raw_alive":
        "RawEpisode/raw_rew_alive",
}


EXPECTED_WEIGHTS = {
    "tracking_lin_vel": 2.2,
    "tracking_ang_vel": 1.5,
    "penalty_ang_vel_xy": -1.0,
    "penalty_orientation": -10.0,
    "penalty_action_rate": -2.0,
    "feet_phase": 5.0,
    "pose": -0.5,
    "penalty_close_feet_xy": -10.0,
    "penalty_feet_ori": -5.0,
    "alive": 10.0,
}


RAW_PAIRS = {
    "tracking_lin_vel":
        "raw_tracking_lin_vel",

    "tracking_ang_vel":
        "raw_tracking_ang_vel",

    "penalty_ang_vel_xy":
        "raw_penalty_ang_vel_xy",

    "penalty_orientation":
        "raw_penalty_orientation",

    "penalty_action_rate":
        "raw_penalty_action_rate",

    "feet_phase":
        "raw_feet_phase",

    "pose":
        "raw_pose",

    "penalty_close_feet_xy":
        "raw_penalty_close_feet_xy",

    "penalty_feet_ori":
        "raw_penalty_feet_ori",

    "alive":
        "raw_alive",
}


def sha256(path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(chunk)

    return h.hexdigest()


def finite(values):
    return [
        float(v)
        for v in values
        if (
            v is not None
            and math.isfinite(float(v))
        )
    ]


def describe(values):
    values = finite(values)

    if not values:
        return {
            "n": 0,
            "mean": None,
            "sd": None,
            "median": None,
            "min": None,
            "max": None,
        }

    return {
        "n":
            len(values),

        "mean":
            statistics.fmean(values),

        "sd":
            (
                statistics.pstdev(values)
                if len(values) > 1
                else 0.0
            ),

        "median":
            statistics.median(values),

        "min":
            min(values),

        "max":
            max(values),
    }


def discover_event_file(run_dir):
    files = sorted(
        run_dir.glob(
            "events.out.tfevents.*"
        )
    )

    if len(files) != 1:
        raise RuntimeError(
            f"{run_dir}: expected exactly one "
            f"TensorBoard event file, found {len(files)}:\n"
            + "\n".join(
                str(p)
                for p in files
            )
        )

    return files[0]


def load_event_file(path):

    from tensorboard.backend.event_processing.event_accumulator import (
        EventAccumulator,
    )

    accumulator = EventAccumulator(
        str(path),
        size_guidance={
            "scalars": 0,
        },
    )

    accumulator.Reload()

    available = set(
        accumulator.Tags().get(
            "scalars",
            [],
        )
    )

    required = (
        set(TAGS.values())
        | set(RAW_TAGS.values())
    )

    missing = sorted(
        required - available
    )

    if missing:
        raise RuntimeError(
            f"{path}: missing required tags:\n"
            + "\n".join(missing)
        )

    result = {}

    all_mapping = {
        **TAGS,
        **RAW_TAGS,
    }

    for metric, tag in all_mapping.items():

        values = {}

        for event in accumulator.Scalars(
            tag
        ):
            step = int(event.step)

            if step in values:
                raise RuntimeError(
                    f"{path}: duplicate step {step} "
                    f"for tag {tag}"
                )

            values[step] = float(
                event.value
            )

        result[metric] = values

    return result


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--run0",
        required=True,
        type=Path,
    )

    parser.add_argument(
        "--run30",
        required=True,
        type=Path,
    )

    parser.add_argument(
        "--run50",
        required=True,
        type=Path,
    )

    parser.add_argument(
        "--legacy-summary",
        required=True,
        type=Path,
    )

    parser.add_argument(
        "--out-dir",
        required=True,
        type=Path,
    )

    args = parser.parse_args()

    run0 = args.run0.resolve()
    run30 = args.run30.resolve()
    run50 = args.run50.resolve()

    out_dir = args.out_dir.resolve()

    out_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # Discover and fingerprint event files.
    # --------------------------------------------------------

    segments = [
        {
            "name":
                "original",

            "run_dir":
                run0,

            "min_exclusive":
                None,

            "max_inclusive":
                30000,
        },

        {
            "name":
                "resume30k",

            "run_dir":
                run30,

            "min_exclusive":
                30000,

            "max_inclusive":
                50000,
        },

        {
            "name":
                "resume50k",

            "run_dir":
                run50,

            "min_exclusive":
                50000,

            "max_inclusive":
                80000,
        },
    ]

    for segment in segments:

        if not segment[
            "run_dir"
        ].is_dir():
            raise FileNotFoundError(
                segment["run_dir"]
            )

        event = discover_event_file(
            segment["run_dir"]
        )

        segment[
            "event_file"
        ] = event

        segment[
            "event_sha256"
        ] = sha256(event)

        segment[
            "event_size_bytes"
        ] = event.stat().st_size

        segment[
            "series"
        ] = load_event_file(
            event
        )

    print(
        "===== TUNED EVENT FILES ====="
    )

    for segment in segments:

        print()
        print(
            f"segment="
            f"{segment['name']}"
        )

        print(
            f"event="
            f"{segment['event_file']}"
        )

        print(
            f"size_bytes="
            f"{segment['event_size_bytes']}"
        )

        print(
            f"sha256="
            f"{segment['event_sha256']}"
        )

        reward_steps = sorted(
            segment[
                "series"
            ][
                "mean_reward"
            ]
        )

        print(
            f"mean_reward_first="
            f"{reward_steps[0]}"
        )

        print(
            f"mean_reward_last="
            f"{reward_steps[-1]}"
        )

        print(
            f"mean_reward_count="
            f"{len(reward_steps)}"
        )

    # --------------------------------------------------------
    # Canonical branch-aware series.
    # --------------------------------------------------------

    canonical = []

    all_metrics = [
        *TAGS.keys(),
        *RAW_TAGS.keys(),
    ]

    for segment in segments:

        series = segment[
            "series"
        ]

        reward_steps = sorted(
            series["mean_reward"]
        )

        selected_steps = [
            step
            for step in reward_steps
            if (
                (
                    segment[
                        "min_exclusive"
                    ]
                    is None
                    or step
                    > segment[
                        "min_exclusive"
                    ]
                )
                and (
                    segment[
                        "max_inclusive"
                    ]
                    is None
                    or step
                    <= segment[
                        "max_inclusive"
                    ]
                )
            )
        ]

        print()
        print(
            f"segment="
            f"{segment['name']} "
            f"selected_rows="
            f"{len(selected_steps)}"
        )

        if selected_steps:
            print(
                f"selected_first="
                f"{selected_steps[0]}"
            )

            print(
                f"selected_last="
                f"{selected_steps[-1]}"
            )

        for step in selected_steps:

            row = {
                "segment":
                    segment[
                        "name"
                    ],

                "iteration":
                    step,

                "target_iteration":
                    80000,
            }

            for metric in all_metrics:
                row[metric] = (
                    series[
                        metric
                    ].get(step)
                )

            canonical.append(
                row
            )

    canonical.sort(
        key=lambda row:
            row["iteration"]
    )

    steps = [
        row["iteration"]
        for row in canonical
    ]

    expected_steps = list(
        range(
            550,
            80001,
            10,
        )
    )

    # --------------------------------------------------------
    # Resume-boundary logging gaps.
    #
    # TensorBoard logging does not begin immediately after
    # either resumed process starts:
    #
    # resume30k begins logging at 30040
    # resume50k begins logging at 50050
    #
    # Therefore the following seven iterations are absent
    # from the branch-selected TensorBoard lineage.
    #
    # They are deliberately NOT interpolated and are NOT
    # replaced using the discarded post-30k trajectory.
    # --------------------------------------------------------

    expected_resume_logging_gaps = [
        30010,
        30020,
        30030,
        50010,
        50020,
        50030,
        50040,
    ]

    missing_steps = sorted(
        set(expected_steps)
        - set(steps)
    )

    unexpected_steps = sorted(
        set(steps)
        - set(expected_steps)
    )

    assert (
        missing_steps
        == expected_resume_logging_gaps
    ), (
        "Unexpected canonical TensorBoard gaps. "
        f"Expected {expected_resume_logging_gaps}, "
        f"observed {missing_steps}"
    )

    assert not unexpected_steps, (
        "Unexpected TensorBoard iterations found: "
        f"{unexpected_steps}"
    )

    assert len(
        set(steps)
    ) == len(steps)

    assert len(canonical) == (
        len(expected_steps)
        - len(expected_resume_logging_gaps)
    )

    print()
    print(
        "===== CANONICAL GRID ====="
    )

    print(
        f"expected_full_grid_rows="
        f"{len(expected_steps)}"
    )

    print(
        f"canonical_rows="
        f"{len(canonical)}"
    )

    print(
        f"canonical_first="
        f"{steps[0]}"
    )

    print(
        f"canonical_last="
        f"{steps[-1]}"
    )

    print(
        "missing_resume_logging_steps="
        + ",".join(
            str(step)
            for step
            in missing_steps
        )
    )

    print(
        f"missing_resume_logging_count="
        f"{len(missing_steps)}"
    )

    print(
        "interpolation_used=NO"
    )

    print(
        "discarded_branch_backfill_used=NO"
    )

    print(
        "canonical_grid="
        "PASS_WITH_DOCUMENTED_RESUME_GAPS"
    )

    # --------------------------------------------------------
    # Raw/weighted semantic confirmation for Tuned.
    # --------------------------------------------------------

    semantic_rows = []

    for weighted, raw in RAW_PAIRS.items():

        ratios = []

        for row in canonical:

            w = row[
                weighted
            ]

            r = row[
                raw
            ]

            if (
                w is None
                or r is None
                or not math.isfinite(
                    float(w)
                )
                or not math.isfinite(
                    float(r)
                )
                or abs(
                    float(r)
                ) < 1e-12
            ):
                continue

            ratios.append(
                float(w)
                / float(r)
            )

        ratio_stats = describe(
            ratios
        )

        weight = (
            EXPECTED_WEIGHTS[
                weighted
            ]
        )

        factor_values = [
            ratio / weight
            for ratio in ratios
        ]

        factor_stats = describe(
            factor_values
        )

        semantic_rows.append({
            "metric":
                weighted,

            "weight":
                weight,

            "ratio_n":
                ratio_stats["n"],

            "episode_raw_ratio_median":
                ratio_stats["median"],

            "ratio_divided_by_weight_median":
                factor_stats["median"],

            "ratio_divided_by_weight_sd":
                factor_stats["sd"],
        })

    print()
    print(
        "===== TUNED REWARD SEMANTICS ====="
    )

    for row in semantic_rows:
        print(
            f"{row['metric']:24s} "
            f"weight="
            f"{row['weight']:7.3f} "
            f"Episode/Raw="
            f"{row['episode_raw_ratio_median']:10.6f} "
            f"factor="
            f"{row['ratio_divided_by_weight_median']:.9f} "
            f"n="
            f"{row['ratio_n']}"
        )

    # --------------------------------------------------------
    # Write raw canonical time series.
    # --------------------------------------------------------

    timeseries = (
        out_dir
        / "tuned_training_timeseries_tensorboard_550_80k.csv"
    )

    ts_columns = [
        "segment",
        "iteration",
        "target_iteration",
        *all_metrics,
    ]

    with timeseries.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=
                ts_columns,
        )

        writer.writeheader()
        writer.writerows(
            canonical
        )

    # --------------------------------------------------------
    # 500-iteration checkpoint summaries.
    # --------------------------------------------------------

    checkpoints = list(
        range(
            5000,
            80001,
            5000,
        )
    )

    summaries = []

    for checkpoint in checkpoints:

        window = [
            row
            for row in canonical
            if (
                checkpoint - 500
                < row["iteration"]
                <= checkpoint
            )
        ]

        assert len(window) == 50, (
            f"checkpoint={checkpoint}: "
            f"expected 50 canonical rows, "
            f"got {len(window)}"
        )

        row = {
            "step":
                checkpoint,

            "window_start_exclusive":
                checkpoint - 500,

            "window_end_inclusive":
                checkpoint,

            "samples":
                50,
        }

        for metric in all_metrics:

            stats = describe(
                [
                    item[
                        metric
                    ]
                    for item
                    in window
                ]
            )

            for stat, value in stats.items():
                row[
                    f"{metric}_{stat}_500"
                ] = value

            row[
                f"{metric}_missing_500"
            ] = (
                50
                - stats["n"]
            )

        summaries.append(
            row
        )

    summary_path = (
        out_dir
        / "tuned_checkpoint_summary_tensorboard_5k_80k.csv"
    )

    summary_columns = list(
        summaries[0].keys()
    )

    with summary_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=
                summary_columns,
        )

        writer.writeheader()
        writer.writerows(
            summaries
        )

    # --------------------------------------------------------
    # Cross-check against earlier console-derived summary.
    # --------------------------------------------------------

    legacy_path = (
        args.legacy_summary.resolve()
    )

    if not legacy_path.is_file():
        raise FileNotFoundError(
            legacy_path
        )

    with legacy_path.open(
        newline="",
        encoding="utf-8",
    ) as f:
        legacy = {
            int(row["step"]):
                row
            for row
            in csv.DictReader(f)
        }

    current = {
        int(row["step"]):
            row
        for row
        in summaries
    }

    crosscheck_metrics = [
        "mean_reward",
        "env_average_episode_length",
        "tracking_lin_vel",
        "tracking_ang_vel",
        "pose",
        "penalty_close_feet_xy",
        "penalty_action_rate",
        "penalty_feet_ori",
        "action_clip_frac",
        "actor_loss",
        "qf_loss",
        "alpha_loss",
    ]

    crosscheck_rows = []

    for step in checkpoints:

        for metric in crosscheck_metrics:

            legacy_key = (
                f"{metric}_mean_500"
            )

            if (
                legacy_key
                not in legacy[step]
            ):
                continue

            old_text = (
                legacy[step][
                    legacy_key
                ]
            )

            if old_text in (
                "",
                "None",
                None,
            ):
                continue

            old = float(
                old_text
            )

            new = float(
                current[step][
                    legacy_key
                ]
            )

            crosscheck_rows.append({
                "step":
                    step,

                "metric":
                    metric,

                "legacy_console_mean":
                    old,

                "tensorboard_mean":
                    new,

                "absolute_difference":
                    abs(
                        new - old
                    ),
            })

    crosscheck_csv = (
        out_dir
        / "tuned_console_vs_tensorboard_crosscheck.csv"
    )

    with crosscheck_csv.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(
                crosscheck_rows[0].keys()
            ),
        )

        writer.writeheader()
        writer.writerows(
            crosscheck_rows
        )

    max_difference = max(
        row[
            "absolute_difference"
        ]
        for row
        in crosscheck_rows
    )

    mean_difference = (
        statistics.fmean(
            row[
                "absolute_difference"
            ]
            for row
            in crosscheck_rows
        )
    )

    print()
    print(
        "===== CONSOLE VS TENSORBOARD CROSS-CHECK ====="
    )

    print(
        f"crosscheck_values="
        f"{len(crosscheck_rows)}"
    )

    print(
        f"max_absolute_difference="
        f"{max_difference:.12g}"
    )

    print(
        f"mean_absolute_difference="
        f"{mean_difference:.12g}"
    )

    # --------------------------------------------------------
    # Training leaders, including raw tracking.
    # --------------------------------------------------------

    print()
    print(
        "===== TUNED CHECKPOINT SUMMARY ====="
    )

    print(
        "step reward ep_len "
        "weighted_lin raw_lin "
        "weighted_ang raw_ang "
        "pose raw_pose"
    )

    for row in summaries:
        print(
            f"{row['step']:5d} "
            f"{row['mean_reward_mean_500']:8.3f} "
            f"{row['env_average_episode_length_mean_500']:8.2f} "
            f"{row['tracking_lin_vel_mean_500']:8.4f} "
            f"{row['raw_tracking_lin_vel_mean_500']:8.4f} "
            f"{row['tracking_ang_vel_mean_500']:8.4f} "
            f"{row['raw_tracking_ang_vel_mean_500']:8.4f} "
            f"{row['pose_mean_500']:8.4f} "
            f"{row['raw_pose_mean_500']:8.4f}"
        )

    reward_leader = max(
        summaries,
        key=lambda row:
            row[
                "mean_reward_mean_500"
            ],
    )

    raw_lin_leader = max(
        summaries,
        key=lambda row:
            row[
                "raw_tracking_lin_vel_mean_500"
            ],
    )

    raw_ang_leader = max(
        summaries,
        key=lambda row:
            row[
                "raw_tracking_ang_vel_mean_500"
            ],
    )

    ep_leader = max(
        summaries,
        key=lambda row:
            row[
                "env_average_episode_length_mean_500"
            ],
    )

    print()
    print(
        "===== TUNED LEADERS ====="
    )

    print(
        f"reward_leader="
        f"{reward_leader['step']} "
        f"value="
        f"{reward_leader['mean_reward_mean_500']:.4f}"
    )

    print(
        f"raw_linear_leader="
        f"{raw_lin_leader['step']} "
        f"value="
        f"{raw_lin_leader['raw_tracking_lin_vel_mean_500']:.4f}"
    )

    print(
        f"raw_angular_leader="
        f"{raw_ang_leader['step']} "
        f"value="
        f"{raw_ang_leader['raw_tracking_ang_vel_mean_500']:.4f}"
    )

    print(
        f"episode_length_leader="
        f"{ep_leader['step']} "
        f"value="
        f"{ep_leader['env_average_episode_length_mean_500']:.2f}"
    )

    # --------------------------------------------------------
    # Provenance.
    # --------------------------------------------------------

    semantics_csv = (
        out_dir
        / "tuned_reward_semantics.csv"
    )

    with semantics_csv.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(
                semantic_rows[0].keys()
            ),
        )

        writer.writeheader()
        writer.writerows(
            semantic_rows
        )

    provenance = {
        "experiment":
            "Tuned HoloSoma 5k-80k",

        "branch_boundaries": {
            "original":
                "<=30000",

            "resume30k":
                "30000<iteration<=50000",

            "resume50k":
                "50000<iteration<=80000",
        },

        "segments": [
            {
                "name":
                    s["name"],

                "run_dir":
                    str(
                        s["run_dir"]
                    ),

                "event_file":
                    str(
                        s["event_file"]
                    ),

                "event_size_bytes":
                    s[
                        "event_size_bytes"
                    ],

                "event_sha256":
                    s[
                        "event_sha256"
                    ],

                "min_exclusive":
                    s[
                        "min_exclusive"
                    ],

                "max_inclusive":
                    s[
                        "max_inclusive"
                    ],
            }
            for s in segments
        ],

        "canonical_grid": {
            "first":
                550,

            "last":
                80000,

            "interval":
                10,

            "expected_full_grid_rows":
                len(expected_steps),

            "observed_rows":
                len(canonical),

            "missing_resume_logging_steps":
                missing_steps,

            "missing_resume_logging_count":
                len(missing_steps),

            "interpolation_used":
                False,

            "discarded_branch_backfill_used":
                False,

            "interpretation":
                (
                    "Seven TensorBoard scalar points are "
                    "absent immediately after resumed "
                    "process startup. They are preserved "
                    "as documented logging gaps and do not "
                    "fall inside any trailing 500-iteration "
                    "checkpoint analysis window."
                ),
        },

        "window_definition":
            "checkpoint - 500 < iteration <= checkpoint",

        "rows_per_checkpoint_window":
            50,

        "standard_deviation":
            "population standard deviation",

        "tag_mapping":
            TAGS,

        "raw_tag_mapping":
            RAW_TAGS,

        "reward_weights":
            EXPECTED_WEIGHTS,

        "legacy_console_summary":
            str(
                legacy_path
            ),

        "console_tensorboard_crosscheck": {
            "values":
                len(
                    crosscheck_rows
                ),

            "max_absolute_difference":
                max_difference,

            "mean_absolute_difference":
                mean_difference,
        },
    }

    provenance_path = (
        out_dir
        / "tuned_tensorboard_provenance.json"
    )

    provenance_path.write_text(
        json.dumps(
            provenance,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    print()
    print(
        "===== GENERATED FILES ====="
    )

    print(
        f"timeseries="
        f"{timeseries}"
    )

    print(
        f"summary="
        f"{summary_path}"
    )

    print(
        f"semantics="
        f"{semantics_csv}"
    )

    print(
        f"crosscheck="
        f"{crosscheck_csv}"
    )

    print(
        f"provenance="
        f"{provenance_path}"
    )

    print()
    print(
        "TUNED_TENSORBOARD_DATASET=PASS"
    )


if __name__ == "__main__":
    main()
