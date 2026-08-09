#!/usr/bin/env python3

"""
HOLOHI Stage 4

Descriptive Original-vs-Tuned training comparison.

Important methodological rules:
- Total reward is NOT treated as a common objective because reward
  configuration differs.
- Episode/rew_* weighted components are NOT used for tracking
  comparisons when their weights differ.
- RawEpisode/raw_rew_tracking_lin_vel is used for the linear
  training-side comparison because only its outer reward weight changed.
- raw_pose is NOT treated as a common posture metric because the
  internal pose-weight vector itself changed.
- No p-values or independent-sample claims are made from temporally
  correlated logging observations.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt


COMPARABLE = {
    "env_average_episode_length_mean_500":
        "Average episode length",

    "raw_tracking_lin_vel_mean_500":
        "Raw linear-tracking reward",

    "raw_tracking_ang_vel_mean_500":
        "Raw angular-tracking reward",

    "raw_penalty_ang_vel_xy_mean_500":
        "Raw angular-velocity-XY penalty",

    "raw_penalty_orientation_mean_500":
        "Raw orientation penalty",

    "raw_penalty_action_rate_mean_500":
        "Raw action-rate penalty",

    "raw_feet_phase_mean_500":
        "Raw feet-phase reward",

    "raw_penalty_close_feet_xy_mean_500":
        "Raw close-feet penalty",

    "raw_penalty_feet_ori_mean_500":
        "Raw feet-orientation penalty",

    "raw_alive_mean_500":
        "Raw alive reward",

    "action_clip_frac_mean_500":
        "Action clipping fraction",
}


PRIMARY = [
    "env_average_episode_length_mean_500",
    "raw_tracking_lin_vel_mean_500",
    "raw_tracking_ang_vel_mean_500",
    "raw_penalty_action_rate_mean_500",
    "action_clip_frac_mean_500",
]


def read_csv(path):
    with path.open(
        newline="",
        encoding="utf-8",
    ) as f:
        return list(
            csv.DictReader(f)
        )


def f(row, key):
    value = row.get(key)

    if value in (
        None,
        "",
        "None",
        "nan",
        "NaN",
    ):
        return None

    return float(value)


def percent_delta(new, old):
    if (
        old is None
        or new is None
        or abs(old) < 1e-12
    ):
        return None

    return (
        (new - old)
        / abs(old)
        * 100.0
    )


def leader(rows, metric):
    candidates = [
        row
        for row in rows
        if f(row, metric)
        is not None
    ]

    return max(
        candidates,
        key=lambda row:
            f(row, metric),
    )


def training_selection(rows):
    """
    Within-run checkpoint screening rule.

    Primary:
        highest mean_reward_mean_500

    Tie-break 1:
        env_average_episode_length_mean_500

    Tie-break 2:
        raw_tracking_lin_vel_mean_500

    This selects a candidate for deployment testing.
    It does NOT establish final behavioral superiority.
    """

    return max(
        rows,
        key=lambda row: (
            f(
                row,
                "mean_reward_mean_500",
            ),
            f(
                row,
                "env_average_episode_length_mean_500",
            ),
            f(
                row,
                "raw_tracking_lin_vel_mean_500",
            ),
        ),
    )


def write_csv(path, rows):
    if not rows:
        raise RuntimeError(
            f"No rows for {path}"
        )

    with path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(
                rows[0].keys()
            ),
        )

        writer.writeheader()
        writer.writerows(rows)


def plot_metric(
    original,
    tuned,
    key,
    ylabel,
    title,
    output,
):

    x_o = [
        int(row["step"])
        for row in original
    ]

    y_o = [
        f(row, key)
        for row in original
    ]

    x_t = [
        int(row["step"])
        for row in tuned
    ]

    y_t = [
        f(row, key)
        for row in tuned
    ]

    fig, ax = plt.subplots(
        figsize=(8.0, 4.8)
    )

    ax.plot(
        x_o,
        y_o,
        marker="o",
        label="Original",
    )

    ax.plot(
        x_t,
        y_t,
        marker="o",
        label="Tuned",
    )

    # Tuned resume boundaries.
    ax.axvline(
        30000,
        linestyle="--",
        linewidth=1,
        label="Tuned resume boundary",
    )

    ax.axvline(
        50000,
        linestyle="--",
        linewidth=1,
    )

    ax.set_xlabel(
        "Training iteration"
    )

    ax.set_ylabel(
        ylabel
    )

    ax.set_title(
        title
    )

    ax.grid(
        True,
        alpha=0.25,
    )

    ax.legend()

    fig.tight_layout()

    fig.savefig(
        output,
        dpi=180,
    )

    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--original-summary",
        required=True,
        type=Path,
    )

    parser.add_argument(
        "--tuned-summary",
        required=True,
        type=Path,
    )

    parser.add_argument(
        "--out-dir",
        required=True,
        type=Path,
    )

    args = parser.parse_args()

    original = read_csv(
        args.original_summary.resolve()
    )

    tuned = read_csv(
        args.tuned_summary.resolve()
    )

    out = args.out_dir.resolve()

    out.mkdir(
        parents=True,
        exist_ok=True,
    )

    if len(original) != 16:
        raise RuntimeError(
            f"Expected 16 Original checkpoint rows, got {len(original)}"
        )

    if len(tuned) != 16:
        raise RuntimeError(
            f"Expected 16 Tuned checkpoint rows, got {len(tuned)}"
        )

    original_by_step = {
        int(row["step"]):
            row
        for row in original
    }

    tuned_by_step = {
        int(row["step"]):
            row
        for row in tuned
    }

    expected_steps = list(
        range(
            5000,
            80001,
            5000,
        )
    )

    assert sorted(
        original_by_step
    ) == expected_steps

    assert sorted(
        tuned_by_step
    ) == expected_steps

    print(
        "checkpoint_alignment=PASS"
    )

    # --------------------------------------------------------
    # Full checkpoint-by-checkpoint comparable table.
    # --------------------------------------------------------

    comparison_rows = []

    for step in expected_steps:

        o = original_by_step[step]
        t = tuned_by_step[step]

        row = {
            "step":
                step,
        }

        for metric, label in COMPARABLE.items():

            ov = f(
                o,
                metric,
            )

            tv = f(
                t,
                metric,
            )

            prefix = (
                metric
                .replace(
                    "_mean_500",
                    "",
                )
            )

            row[
                f"original_{prefix}"
            ] = ov

            row[
                f"tuned_{prefix}"
            ] = tv

            row[
                f"delta_tuned_minus_original_{prefix}"
            ] = (
                tv - ov
                if (
                    tv is not None
                    and ov is not None
                )
                else None
            )

        comparison_rows.append(
            row
        )

    comparison_csv = (
        out
        / "checkpoint_comparison_5k_80k.csv"
    )

    write_csv(
        comparison_csv,
        comparison_rows,
    )

    # --------------------------------------------------------
    # Fixed-budget 80k comparison.
    # --------------------------------------------------------

    fixed_rows = []

    o80 = original_by_step[80000]
    t80 = tuned_by_step[80000]

    for metric, label in COMPARABLE.items():

        ov = f(
            o80,
            metric,
        )

        tv = f(
            t80,
            metric,
        )

        fixed_rows.append({
            "metric":
                metric,

            "label":
                label,

            "original_80k":
                ov,

            "tuned_80k":
                tv,

            "absolute_delta_tuned_minus_original":
                (
                    tv - ov
                    if (
                        tv is not None
                        and ov is not None
                    )
                    else None
                ),

            "percent_delta_vs_original":
                percent_delta(
                    tv,
                    ov,
                ),
        })

    fixed_csv = (
        out
        / "fixed_budget_80k_comparison.csv"
    )

    write_csv(
        fixed_csv,
        fixed_rows,
    )

    # --------------------------------------------------------
    # Reward diagnostic.
    #
    # Same numeric quantity name, but different reward objective.
    # Never label delta as behavioral improvement.
    # --------------------------------------------------------

    reward_rows = []

    for step in expected_steps:

        o = original_by_step[step]
        t = tuned_by_step[step]

        reward_rows.append({
            "step":
                step,

            "original_mean_reward":
                f(
                    o,
                    "mean_reward_mean_500",
                ),

            "tuned_mean_reward":
                f(
                    t,
                    "mean_reward_mean_500",
                ),

            "interpretation":
                (
                    "within-run learning diagnostic only; "
                    "cross-run objective scale differs"
                ),
        })

    reward_csv = (
        out
        / "total_reward_diagnostic_not_common_objective.csv"
    )

    write_csv(
        reward_csv,
        reward_rows,
    )

    # --------------------------------------------------------
    # raw_pose diagnostic.
    #
    # Not treated as a common posture metric because hip-roll
    # entries inside the pose-weight vector changed.
    # --------------------------------------------------------

    pose_rows = []

    for step in expected_steps:

        o = original_by_step[step]
        t = tuned_by_step[step]

        pose_rows.append({
            "step":
                step,

            "original_raw_pose":
                f(
                    o,
                    "raw_pose_mean_500",
                ),

            "tuned_raw_pose":
                f(
                    t,
                    "raw_pose_mean_500",
                ),

            "interpretation":
                (
                    "not a common posture metric; "
                    "internal pose weighting changed"
                ),
        })

    pose_csv = (
        out
        / "raw_pose_diagnostic_not_common_metric.csv"
    )

    write_csv(
        pose_csv,
        pose_rows,
    )

    # --------------------------------------------------------
    # Within-run reward-selected deployment candidates.
    # --------------------------------------------------------

    best_original = (
        training_selection(
            original
        )
    )

    best_tuned = (
        training_selection(
            tuned
        )
    )

    selected_rows = [
        {
            "experiment":
                "Original",

            "selected_checkpoint":
                int(
                    best_original[
                        "step"
                    ]
                ),

            "selection_mean_reward":
                f(
                    best_original,
                    "mean_reward_mean_500",
                ),

            "episode_length":
                f(
                    best_original,
                    "env_average_episode_length_mean_500",
                ),

            "raw_tracking_lin_vel":
                f(
                    best_original,
                    "raw_tracking_lin_vel_mean_500",
                ),

            "raw_tracking_ang_vel":
                f(
                    best_original,
                    "raw_tracking_ang_vel_mean_500",
                ),

            "status":
                "training-screening candidate only",
        },

        {
            "experiment":
                "Tuned",

            "selected_checkpoint":
                int(
                    best_tuned[
                        "step"
                    ]
                ),

            "selection_mean_reward":
                f(
                    best_tuned,
                    "mean_reward_mean_500",
                ),

            "episode_length":
                f(
                    best_tuned,
                    "env_average_episode_length_mean_500",
                ),

            "raw_tracking_lin_vel":
                f(
                    best_tuned,
                    "raw_tracking_lin_vel_mean_500",
                ),

            "raw_tracking_ang_vel":
                f(
                    best_tuned,
                    "raw_tracking_ang_vel_mean_500",
                ),

            "status":
                "training-screening candidate only",
        },
    ]

    selected_csv = (
        out
        / "within_run_training_selected_candidates.csv"
    )

    write_csv(
        selected_csv,
        selected_rows,
    )

    # --------------------------------------------------------
    # Metric-wise leaders.
    # --------------------------------------------------------

    leader_metrics = {
        "raw_tracking_lin_vel_mean_500":
            "Raw linear tracking",

        "raw_tracking_ang_vel_mean_500":
            "Raw angular tracking",

        "env_average_episode_length_mean_500":
            "Episode length",
    }

    leader_rows = []

    for metric, label in leader_metrics.items():

        o = leader(
            original,
            metric,
        )

        t = leader(
            tuned,
            metric,
        )

        leader_rows.append({
            "metric":
                label,

            "original_best_checkpoint":
                int(o["step"]),

            "original_best_value":
                f(o, metric),

            "tuned_best_checkpoint":
                int(t["step"]),

            "tuned_best_value":
                f(t, metric),

            "delta_tuned_minus_original":
                (
                    f(t, metric)
                    - f(o, metric)
                ),
        })

    leader_csv = (
        out
        / "metricwise_training_leaders.csv"
    )

    write_csv(
        leader_csv,
        leader_rows,
    )

    # --------------------------------------------------------
    # Figures.
    # --------------------------------------------------------

    plot_metric(
        original,
        tuned,
        "raw_tracking_lin_vel_mean_500",
        "Raw linear-tracking reward",
        (
            "Raw linear-tracking reward "
            "(common reward function)"
        ),
        out
        / "01_raw_linear_tracking.png",
    )

    plot_metric(
        original,
        tuned,
        "raw_tracking_ang_vel_mean_500",
        "Raw angular-tracking reward",
        (
            "Raw angular-tracking reward "
            "(common reward function)"
        ),
        out
        / "02_raw_angular_tracking.png",
    )

    plot_metric(
        original,
        tuned,
        "env_average_episode_length_mean_500",
        "Average episode length",
        "Average episode length",
        out
        / "03_episode_length.png",
    )

    plot_metric(
        original,
        tuned,
        "raw_penalty_action_rate_mean_500",
        "Raw action-rate penalty",
        "Raw action-rate penalty",
        out
        / "04_raw_action_rate.png",
    )

    plot_metric(
        original,
        tuned,
        "action_clip_frac_mean_500",
        "Action clipping fraction",
        "Action clipping fraction",
        out
        / "05_action_clip_fraction.png",
    )

    # Total reward is intentionally kept as a diagnostic plot.
    plot_metric(
        original,
        tuned,
        "mean_reward_mean_500",
        "Mean training reward",
        (
            "Training reward diagnostic "
            "(objectives differ)"
        ),
        out
        / "06_total_reward_not_common_objective.png",
    )

    # --------------------------------------------------------
    # Markdown report.
    # --------------------------------------------------------

    report = (
        out
        / "training_comparison_summary.md"
    )

    with report.open(
        "w",
        encoding="utf-8",
    ) as md:

        md.write(
            "# Original vs Tuned HoloSoma "
            "training comparison\n\n"
        )

        md.write(
            "## Interpretation rules\n\n"
        )

        md.write(
            "- Total reward is used only as a "
            "within-run training diagnostic because "
            "the reward configuration differs.\n"
        )

        md.write(
            "- Raw linear and angular tracking rewards "
            "are used for cross-run training-side "
            "tracking comparisons.\n"
        )

        md.write(
            "- Raw pose is not treated as a common "
            "posture metric because the tuned policy "
            "changes the internal hip-roll pose weights.\n"
        )

        md.write(
            "- Logging windows are temporally correlated "
            "observations, not independent RL training "
            "replicates; no inferential p-values are used.\n"
        )

        md.write(
            "- Final locomotion claims require identical "
            "MuJoCo deployment tests with actual velocity, "
            "stability, posture, and control-effort telemetry.\n\n"
        )

        md.write(
            "## Fixed-budget comparison: 80k\n\n"
        )

        md.write(
            "| Metric | Original | Tuned | "
            "Tuned - Original | % vs Original |\n"
        )

        md.write(
            "|---|---:|---:|---:|---:|\n"
        )

        for row in fixed_rows:

            pct = (
                row[
                    "percent_delta_vs_original"
                ]
            )

            pct_text = (
                f"{pct:.2f}%"
                if pct is not None
                else "NA"
            )

            md.write(
                f"| {row['label']} "
                f"| {row['original_80k']:.6g} "
                f"| {row['tuned_80k']:.6g} "
                f"| "
                f"{row['absolute_delta_tuned_minus_original']:.6g} "
                f"| {pct_text} |\n"
            )

        md.write(
            "\n## Within-run reward-selected "
            "deployment candidates\n\n"
        )

        md.write(
            "| Experiment | Checkpoint | "
            "Own-objective reward | Episode length | "
            "Raw linear | Raw angular |\n"
        )

        md.write(
            "|---|---:|---:|---:|---:|---:|\n"
        )

        for row in selected_rows:

            md.write(
                f"| {row['experiment']} "
                f"| {row['selected_checkpoint']} "
                f"| {row['selection_mean_reward']:.6g} "
                f"| {row['episode_length']:.6g} "
                f"| {row['raw_tracking_lin_vel']:.6g} "
                f"| {row['raw_tracking_ang_vel']:.6g} |\n"
            )

        md.write(
            "\nThese checkpoints are screening "
            "candidates, not final winners.\n\n"
        )

        md.write(
            "## Metric-wise best checkpoints\n\n"
        )

        md.write(
            "| Metric | Original checkpoint | "
            "Original value | Tuned checkpoint | "
            "Tuned value | Tuned - Original |\n"
        )

        md.write(
            "|---|---:|---:|---:|---:|---:|\n"
        )

        for row in leader_rows:

            md.write(
                f"| {row['metric']} "
                f"| {row['original_best_checkpoint']} "
                f"| {row['original_best_value']:.6g} "
                f"| {row['tuned_best_checkpoint']} "
                f"| {row['tuned_best_value']:.6g} "
                f"| {row['delta_tuned_minus_original']:.6g} |\n"
            )

    provenance = {
        "original_summary":
            str(
                args.original_summary.resolve()
            ),

        "tuned_summary":
            str(
                args.tuned_summary.resolve()
            ),

        "comparison_type":
            "descriptive training diagnostics",

        "fixed_budget_checkpoint":
            80000,

        "checkpoint_window":
            "checkpoint - 500 < iteration <= checkpoint",

        "cross_run_total_reward_comparable":
            False,

        "cross_run_weighted_tracking_comparable":
            False,

        "cross_run_raw_linear_tracking_comparable":
            True,

        "cross_run_raw_angular_tracking_comparable":
            True,

        "cross_run_raw_pose_comparable":
            False,

        "inferential_statistics_used":
            False,

        "deployment_required_for_behavioral_conclusion":
            True,
    }

    provenance_path = (
        out
        / "comparison_provenance.json"
    )

    provenance_path.write_text(
        json.dumps(
            provenance,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    # --------------------------------------------------------
    # Console output.
    # --------------------------------------------------------

    print()
    print(
        "===== FIXED-BUDGET 80K ====="
    )

    print(
        "metric | original | tuned | delta | pct"
    )

    for row in fixed_rows:

        pct = (
            row[
                "percent_delta_vs_original"
            ]
        )

        pct_text = (
            f"{pct:+.3f}%"
            if pct is not None
            else "NA"
        )

        print(
            f"{row['label']} | "
            f"{row['original_80k']:.6f} | "
            f"{row['tuned_80k']:.6f} | "
            f"{row['absolute_delta_tuned_minus_original']:+.6f} | "
            f"{pct_text}"
        )

    print()
    print(
        "===== WITHIN-RUN SELECTED CANDIDATES ====="
    )

    for row in selected_rows:
        print(
            f"{row['experiment']} "
            f"checkpoint="
            f"{row['selected_checkpoint']} "
            f"reward="
            f"{row['selection_mean_reward']:.6f} "
            f"ep_len="
            f"{row['episode_length']:.6f} "
            f"raw_lin="
            f"{row['raw_tracking_lin_vel']:.6f} "
            f"raw_ang="
            f"{row['raw_tracking_ang_vel']:.6f}"
        )

    print()
    print(
        "===== METRIC-WISE LEADERS ====="
    )

    for row in leader_rows:
        print(
            f"{row['metric']} | "
            f"Original "
            f"{row['original_best_checkpoint']}="
            f"{row['original_best_value']:.6f} | "
            f"Tuned "
            f"{row['tuned_best_checkpoint']}="
            f"{row['tuned_best_value']:.6f}"
        )

    print()
    print(
        "===== OUTPUTS ====="
    )

    for path in [
        comparison_csv,
        fixed_csv,
        reward_csv,
        pose_csv,
        selected_csv,
        leader_csv,
        report,
        provenance_path,
    ]:
        print(path)

    print()
    print(
        "ORIGINAL_VS_TUNED_TRAINING_COMPARISON=PASS"
    )


if __name__ == "__main__":
    main()
