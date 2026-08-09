#!/usr/bin/env python3
import argparse
import csv
import math
from pathlib import Path

def load_csv(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))

def f(row, key):
    v = row.get(key)
    return float(v) if v not in (None, "", "None") else math.nan

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--original-summary", required=True, type=Path)
    ap.add_argument("--tuned-summary", required=True, type=Path)
    ap.add_argument("--original-timeseries", required=True, type=Path)
    ap.add_argument("--tuned-timeseries", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--window", type=int, default=500)
    ap.add_argument("--tuned-resume-boundary", action="append", type=int, default=[])
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    o = {int(r["step"]): r for r in load_csv(args.original_summary)}
    t = {int(r["step"]): r for r in load_csv(args.tuned_summary)}
    steps = sorted(set(o) & set(t))
    if not steps:
        raise RuntimeError("no shared checkpoints")

    w = args.window
    metrics = [
        "mean_reward",
        "env_average_episode_length",
        "tracking_lin_vel",
        "tracking_ang_vel",
        "pose",
        "penalty_close_feet_xy",
        "penalty_action_rate",
        "penalty_orientation",
        "alive",
    ]

    comparison = []
    for step in steps:
        row = {"step": step}
        for metric in metrics:
            key = f"{metric}_mean_{w}"
            ov, tv = f(o[step], key), f(t[step], key)
            row[f"original_{metric}"] = ov
            row[f"tuned_{metric}"] = tv
            row[f"delta_{metric}"] = tv - ov
            # Percent differences are not written for reward components because
            # reward weights differ across controllers and signed penalties make
            # percent interpretation easy to misuse.
            if metric == "env_average_episode_length" and math.isfinite(ov) and ov != 0:
                row[f"pct_delta_{metric}"] = (tv - ov) / abs(ov) * 100.0
        comparison.append(row)

    out_csv = args.out_dir / "checkpoint_comparison_original_vs_tuned.csv"
    fields = sorted({k for r in comparison for k in r.keys()}, key=lambda x: (x != "step", x))
    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=fields)
        wr.writeheader()
        wr.writerows(comparison)

    # Predeclared training-metric leader: reward mean, then episode length, then linear tracking.
    def leader(rows):
        def key(r):
            return (
                f(r, f"mean_reward_mean_{w}"),
                f(r, f"env_average_episode_length_mean_{w}"),
                f(r, f"tracking_lin_vel_mean_{w}"),
            )
        return max(rows, key=key)

    ol = leader(list(o.values()))
    tl = leader(list(t.values()))

    md = args.out_dir / "comparison_summary.md"
    with md.open("w", encoding="utf-8") as fh:
        fh.write("# Original vs tuned training comparison\n\n")
        fh.write("## Interpretation constraint\n\n")
        fh.write(
            "Raw total reward is not a direct cross-controller behavioral measure because "
            "the reward definitions differ. Training reward is used for within-run learning "
            "diagnostics and checkpoint screening; deployment control metrics determine the "
            "final controller.\n\n"
        )
        fh.write("## Training-metric leaders\n\n")
        fh.write(
            "Leader rule: highest rolling mean reward; tie-break by episode length, "
            "then linear tracking. This is a screening rule, not the final controller-selection rule.\n\n"
        )
        fh.write(f"- Original leader: {ol['step']} steps\n")
        fh.write(f"- Tuned leader: {tl['step']} steps\n\n")
        fh.write("## Fixed-budget 80k\n\n")
        r80 = next(r for r in comparison if r["step"] == 80000)
        fh.write("| Metric | Original 80k | Tuned 80k | Delta |\n|---|---:|---:|---:|\n")
        for metric in metrics:
            fh.write(
                f"| {metric} | {r80[f'original_{metric}']:.6g} | "
                f"{r80[f'tuned_{metric}']:.6g} | {r80[f'delta_{metric}']:.6g} |\n"
            )

    # Figures
    import matplotlib.pyplot as plt

    ots = load_csv(args.original_timeseries)
    tts = load_csv(args.tuned_timeseries)

    fig_metrics = [
        ("mean_reward", "Mean reward"),
        ("tracking_lin_vel", "Linear tracking reward"),
        ("tracking_ang_vel", "Angular tracking reward"),
        ("pose", "Pose reward/penalty"),
        ("env_average_episode_length", "Average episode length"),
        ("penalty_action_rate", "Action-rate penalty"),
    ]

    for metric, ylabel in fig_metrics:
        ox = [int(r["iteration"]) for r in ots if r.get(metric) not in ("", None)]
        oy = [float(r[metric]) for r in ots if r.get(metric) not in ("", None)]
        tx = [int(r["iteration"]) for r in tts if r.get(metric) not in ("", None)]
        ty = [float(r[metric]) for r in tts if r.get(metric) not in ("", None)]
        plt.figure(figsize=(8, 4.8))
        plt.plot(ox, oy, label="Original", linewidth=0.8, alpha=0.7)
        plt.plot(tx, ty, label="Tuned", linewidth=0.8, alpha=0.7)
        for b in args.tuned_resume_boundary:
            plt.axvline(b, linestyle="--", linewidth=0.8, alpha=0.6)
        plt.xlabel("Training iteration")
        plt.ylabel(ylabel)
        plt.legend()
        plt.tight_layout()
        plt.savefig(args.out_dir / f"{metric}_vs_iteration.png", dpi=180)
        plt.close()

    print(f"comparison_csv={out_csv}")
    print(f"summary_md={md}")
    print(f"original_training_leader={ol['step']}")
    print(f"tuned_training_leader={tl['step']}")
    print("EXPERIMENT_COMPARISON=PASS")

if __name__ == "__main__":
    main()
