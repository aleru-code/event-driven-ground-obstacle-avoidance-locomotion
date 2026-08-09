#!/usr/bin/env python3

"""
HOLOHI Stage 2D

Extract the Original HoloSoma 80k TensorBoard run into a
canonical iteration-aligned CSV and 5k checkpoint summaries.

Also compares Episode/rew_* against RawEpisode/raw_rew_*
to determine reward-component scaling semantics.

Read-only with respect to the source event file.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics

from pathlib import Path


# ------------------------------------------------------------
# Exact tag mapping frozen from Stage 2C.
#
# The non-raw names intentionally match the existing tuned
# canonical dataset column names wherever possible.
# ------------------------------------------------------------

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


# Original reward weights from the validated experiment config.
EXPECTED_WEIGHTS = {
    "tracking_lin_vel": 2.0,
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


RAW_PAIR_NAMES = {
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
        float(value)
        for value in values
        if value is not None
        and math.isfinite(float(value))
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


def scalar_dict(accumulator, tag):
    events = accumulator.Scalars(tag)

    result = {}

    for event in events:
        step = int(event.step)

        if step in result:
            raise RuntimeError(
                f"duplicate TensorBoard step "
                f"{step} for tag {tag}"
            )

        result[step] = float(
            event.value
        )

    return result


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--event-file",
        required=True,
        type=Path,
    )

    parser.add_argument(
        "--out-dir",
        required=True,
        type=Path,
    )

    args = parser.parse_args()

    event_file = (
        args.event_file
        .expanduser()
        .resolve()
    )

    out_dir = (
        args.out_dir
        .expanduser()
        .resolve()
    )

    if not event_file.is_file():
        raise FileNotFoundError(
            event_file
        )

    out_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    from tensorboard.backend.event_processing.event_accumulator import (
        EventAccumulator,
    )

    accumulator = EventAccumulator(
        str(event_file),
        size_guidance={
            "scalars": 0,
        },
    )

    accumulator.Reload()

    available_tags = set(
        accumulator.Tags().get(
            "scalars",
            [],
        )
    )

    required_tags = set(
        TAGS.values()
    ) | set(
        RAW_TAGS.values()
    )

    missing_tags = sorted(
        required_tags
        - available_tags
    )

    if missing_tags:
        raise RuntimeError(
            "Required TensorBoard tags missing:\n"
            + "\n".join(missing_tags)
        )

    # --------------------------------------------------------
    # Load scalar series.
    # --------------------------------------------------------

    series = {}

    for name, tag in TAGS.items():
        series[name] = scalar_dict(
            accumulator,
            tag,
        )

    for name, tag in RAW_TAGS.items():
        series[name] = scalar_dict(
            accumulator,
            tag,
        )

    # Train/mean_reward defines the canonical logging grid.
    base_steps = sorted(
        series["mean_reward"]
    )

    assert base_steps, (
        "mean_reward contains no data"
    )

    print(
        f"canonical_first_step="
        f"{base_steps[0]}"
    )

    print(
        f"canonical_last_step="
        f"{base_steps[-1]}"
    )

    print(
        f"canonical_rows="
        f"{len(base_steps)}"
    )

    assert base_steps[0] == 550
    assert base_steps[-1] == 80000
    assert len(base_steps) == 7946

    expected_steps = list(
        range(
            550,
            80001,
            10,
        )
    )

    assert (
        base_steps
        == expected_steps
    ), (
        "Train/mean_reward does not form the "
        "expected exact 10-iteration grid"
    )

    print(
        "canonical_iteration_grid=PASS"
    )

    # --------------------------------------------------------
    # Construct canonical joined rows.
    # Missing Episode values remain blank/None.
    # --------------------------------------------------------

    rows = []

    all_metric_names = [
        *TAGS.keys(),
        *RAW_TAGS.keys(),
    ]

    for step in base_steps:
        row = {
            "segment":
                "original",

            "iteration":
                step,

            "target_iteration":
                80000,
        }

        for metric in all_metric_names:
            row[metric] = (
                series[metric].get(
                    step
                )
            )

        rows.append(row)

    timeseries_path = (
        out_dir
        / "original_training_timeseries_550_80k.csv"
    )

    timeseries_columns = [
        "segment",
        "iteration",
        "target_iteration",
        *all_metric_names,
    ]

    with timeseries_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=
                timeseries_columns,
        )

        writer.writeheader()
        writer.writerows(rows)

    # --------------------------------------------------------
    # Reward-weight semantic audit.
    #
    # If Episode = weight * RawEpisode then the ratio
    # should approximately equal the configured reward weight.
    # --------------------------------------------------------

    semantic_rows = []

    for weighted_name, raw_name in RAW_PAIR_NAMES.items():

        ratios = []

        common_steps = sorted(
            set(series[weighted_name])
            & set(series[raw_name])
        )

        for step in common_steps:
            weighted = (
                series[weighted_name][step]
            )

            raw = (
                series[raw_name][step]
            )

            if (
                math.isfinite(weighted)
                and math.isfinite(raw)
                and abs(raw) > 1e-12
            ):
                ratios.append(
                    weighted / raw
                )

        stats = describe(
            ratios
        )

        expected = (
            EXPECTED_WEIGHTS[
                weighted_name
            ]
        )

        median_ratio = (
            stats["median"]
        )

        abs_error = (
            abs(
                median_ratio
                - expected
            )
            if median_ratio
            is not None
            else None
        )

        consistent = (
            abs_error is not None
            and abs_error < 1e-4
        )

        semantic_rows.append({
            "metric":
                weighted_name,

            "episode_tag":
                TAGS[weighted_name],

            "raw_tag":
                RAW_TAGS[raw_name],

            "expected_weight":
                expected,

            "ratio_samples":
                stats["n"],

            "ratio_mean":
                stats["mean"],

            "ratio_sd":
                stats["sd"],

            "ratio_median":
                stats["median"],

            "ratio_min":
                stats["min"],

            "ratio_max":
                stats["max"],

            "abs_error_median_vs_weight":
                abs_error,

            "consistent_with_weighted_episode":
                consistent,
        })

    semantics_csv = (
        out_dir
        / "original_reward_semantics_audit.csv"
    )

    semantics_md = (
        out_dir
        / "original_reward_semantics_audit.md"
    )

    semantic_columns = list(
        semantic_rows[0].keys()
    )

    with semantics_csv.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=
                semantic_columns,
        )

        writer.writeheader()
        writer.writerows(
            semantic_rows
        )

    with semantics_md.open(
        "w",
        encoding="utf-8",
    ) as f:

        f.write(
            "# Original reward logging semantics audit\n\n"
        )

        f.write(
            "This compares TensorBoard `Episode/rew_*` "
            "against `RawEpisode/raw_rew_*` at matching "
            "training iterations.\n\n"
        )

        f.write(
            "| Metric | Expected weight | "
            "Median Episode/Raw ratio | "
            "Samples | Consistent |\n"
        )

        f.write(
            "|---|---:|---:|---:|:---:|\n"
        )

        for row in semantic_rows:
            f.write(
                f"| `{row['metric']}` "
                f"| {row['expected_weight']:.6g} "
                f"| {row['ratio_median']:.6g} "
                f"| {row['ratio_samples']} "
                f"| "
                f"{'YES' if row['consistent_with_weighted_episode'] else 'NO'} "
                f"|\n"
            )

    # --------------------------------------------------------
    # Checkpoint summaries.
    #
    # Same window definition as tuned:
    #
    # checkpoint - 500 < iteration <= checkpoint
    #
    # 50 canonical rows per checkpoint.
    # Missing per-episode values remain missing and statistics
    # use only finite observations.
    # --------------------------------------------------------

    CHECKPOINTS = list(
        range(
            5000,
            80001,
            5000,
        )
    )

    summary_rows = []

    summary_metrics = [
        *TAGS.keys(),
        *RAW_TAGS.keys(),
    ]

    for checkpoint in CHECKPOINTS:

        window = [
            row
            for row in rows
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

        summary = {
            "step":
                checkpoint,

            "branch":
                "original",

            "window_start_exclusive":
                checkpoint - 500,

            "window_end_inclusive":
                checkpoint,

            "samples":
                len(window),
        }

        for metric in summary_metrics:

            stats = describe(
                [
                    row[metric]
                    for row in window
                ]
            )

            for stat, value in stats.items():
                summary[
                    f"{metric}_{stat}_500"
                ] = value

            summary[
                f"{metric}_missing_500"
            ] = (
                len(window)
                - stats["n"]
            )

        summary_rows.append(
            summary
        )

    summary_path = (
        out_dir
        / "original_checkpoint_summary_5k_80k.csv"
    )

    summary_columns = list(
        summary_rows[0].keys()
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
            summary_rows
        )

    # --------------------------------------------------------
    # Report-ready Markdown.
    # --------------------------------------------------------

    summary_md = (
        out_dir
        / "original_checkpoint_summary_5k_80k.md"
    )

    with summary_md.open(
        "w",
        encoding="utf-8",
    ) as f:

        f.write(
            "# Original HoloSoma checkpoint summary\n\n"
        )

        f.write(
            "Window definition: "
            "`checkpoint - 500 < iteration <= checkpoint`.\n\n"
        )

        f.write(
            "Each checkpoint window contains exactly "
            "50 canonical logging iterations. "
            "Episode-level reward components can contain "
            "missing values when no corresponding episode "
            "summary was emitted at that iteration; these "
            "values are not interpolated.\n\n"
        )

        f.write(
            "| Step | Reward mean | Reward SD | "
            "Episode length | Linear | Angular | "
            "Pose | Action rate | Alive |\n"
        )

        f.write(
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n"
        )

        for row in summary_rows:

            f.write(
                f"| {row['step']} "
                f"| {row['mean_reward_mean_500']:.4f} "
                f"| {row['mean_reward_sd_500']:.4f} "
                f"| {row['env_average_episode_length_mean_500']:.2f} "
                f"| {row['tracking_lin_vel_mean_500']:.4f} "
                f"| {row['tracking_ang_vel_mean_500']:.4f} "
                f"| {row['pose_mean_500']:.4f} "
                f"| {row['penalty_action_rate_mean_500']:.4f} "
                f"| {row['alive_mean_500']:.4f} |\n"
            )

    # --------------------------------------------------------
    # Provenance.
    # --------------------------------------------------------

    provenance_path = (
        out_dir
        / "original_provenance.json"
    )

    provenance = {
        "experiment":
            "Original HoloSoma 80k",

        "source_type":
            "TensorBoard event file",

        "source_event_file":
            str(event_file),

        "source_size_bytes":
            event_file.stat().st_size,

        "source_sha256":
            sha256(event_file),

        "canonical_grid": {
            "first_iteration":
                base_steps[0],

            "last_iteration":
                base_steps[-1],

            "interval":
                10,

            "rows":
                len(base_steps),
        },

        "checkpoint_statistics": {
            "checkpoints":
                CHECKPOINTS,

            "window_definition":
                "checkpoint - 500 < iteration <= checkpoint",

            "canonical_rows_per_window":
                50,

            "standard_deviation":
                "population standard deviation",

            "missing_episode_values":
                "preserved as missing and excluded from finite-value statistics",
        },

        "weighted_tag_mapping":
            TAGS,

        "raw_reward_tag_mapping":
            RAW_TAGS,

        "expected_original_reward_weights":
            EXPECTED_WEIGHTS,

        "generated_files": {
            "timeseries":
                str(timeseries_path),

            "checkpoint_summary":
                str(summary_path),

            "checkpoint_markdown":
                str(summary_md),

            "reward_semantics_csv":
                str(semantics_csv),

            "reward_semantics_markdown":
                str(semantics_md),
        },
    }

    provenance_path.write_text(
        json.dumps(
            provenance,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    # --------------------------------------------------------
    # Terminal evidence.
    # --------------------------------------------------------

    print()
    print(
        "===== REWARD SEMANTICS ====="
    )

    for row in semantic_rows:
        print(
            f"{row['metric']:24s} "
            f"expected="
            f"{row['expected_weight']:7.3f} "
            f"ratio_median="
            f"{row['ratio_median']:10.6f} "
            f"n="
            f"{row['ratio_samples']:4d} "
            f"consistent="
            f"{row['consistent_with_weighted_episode']}"
        )

    print()
    print(
        "===== ORIGINAL CHECKPOINT SUMMARY ====="
    )

    print(
        "step reward reward_sd ep_len "
        "lin ang pose action_rate alive "
        "lin_n"
    )

    for row in summary_rows:
        print(
            f"{row['step']:5d} "
            f"{row['mean_reward_mean_500']:8.3f} "
            f"{row['mean_reward_sd_500']:8.3f} "
            f"{row['env_average_episode_length_mean_500']:8.2f} "
            f"{row['tracking_lin_vel_mean_500']:7.4f} "
            f"{row['tracking_ang_vel_mean_500']:7.4f} "
            f"{row['pose_mean_500']:8.4f} "
            f"{row['penalty_action_rate_mean_500']:10.4f} "
            f"{row['alive_mean_500']:8.4f} "
            f"{row['tracking_lin_vel_n_500']:2d}"
        )

    print()
    print(
        "===== TRAINING-METRIC LEADERS ====="
    )

    reward_leader = max(
        summary_rows,
        key=lambda row:
            row[
                "mean_reward_mean_500"
            ],
    )

    linear_leader = max(
        summary_rows,
        key=lambda row:
            row[
                "tracking_lin_vel_mean_500"
            ],
    )

    angular_leader = max(
        summary_rows,
        key=lambda row:
            row[
                "tracking_ang_vel_mean_500"
            ],
    )

    episode_leader = max(
        summary_rows,
        key=lambda row:
            row[
                "env_average_episode_length_mean_500"
            ],
    )

    print(
        f"reward_leader="
        f"{reward_leader['step']} "
        f"value="
        f"{reward_leader['mean_reward_mean_500']:.4f}"
    )

    print(
        f"linear_leader="
        f"{linear_leader['step']} "
        f"value="
        f"{linear_leader['tracking_lin_vel_mean_500']:.4f}"
    )

    print(
        f"angular_leader="
        f"{angular_leader['step']} "
        f"value="
        f"{angular_leader['tracking_ang_vel_mean_500']:.4f}"
    )

    print(
        f"episode_length_leader="
        f"{episode_leader['step']} "
        f"value="
        f"{episode_leader['env_average_episode_length_mean_500']:.2f}"
    )

    print()
    print(
        "===== GENERATED FILES ====="
    )

    print(
        f"timeseries={timeseries_path}"
    )

    print(
        f"summary={summary_path}"
    )

    print(
        f"summary_md={summary_md}"
    )

    print(
        f"semantics_csv={semantics_csv}"
    )

    print(
        f"semantics_md={semantics_md}"
    )

    print(
        f"provenance={provenance_path}"
    )

    print()
    print(
        "ORIGINAL_CANONICAL_DATASET=PASS"
    )


if __name__ == "__main__":
    main()
