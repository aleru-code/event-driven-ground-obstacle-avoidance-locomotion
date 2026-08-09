#!/usr/bin/env python3
import argparse
import csv
import hashlib
import json
import math
import re
import statistics
from pathlib import Path

ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
ITER_RE = re.compile(r"Learning iteration\s+(\d+)/(\d+)")

METRICS = {
    "mean_reward": r"Mean reward:\s*([-+0-9.eE]+)",
    "mean_episode_length": r"Mean episode length:\s*([-+0-9.eE]+)",
    "env_average_episode_length": r"Env/average_episode_length:\s*([-+0-9.eE]+)",
    "tracking_lin_vel": r"Mean episode rew_tracking_lin_vel:\s*([-+0-9.eE]+)",
    "tracking_ang_vel": r"Mean episode rew_tracking_ang_vel:\s*([-+0-9.eE]+)",
    "penalty_ang_vel_xy": r"Mean episode rew_penalty_ang_vel_xy:\s*([-+0-9.eE]+)",
    "penalty_orientation": r"Mean episode rew_penalty_orientation:\s*([-+0-9.eE]+)",
    "penalty_action_rate": r"Mean episode rew_penalty_action_rate:\s*([-+0-9.eE]+)",
    "feet_phase": r"Mean episode rew_feet_phase:\s*([-+0-9.eE]+)",
    "pose": r"Mean episode rew_pose:\s*([-+0-9.eE]+)",
    "penalty_close_feet_xy": r"Mean episode rew_penalty_close_feet_xy:\s*([-+0-9.eE]+)",
    "penalty_feet_ori": r"Mean episode rew_penalty_feet_ori:\s*([-+0-9.eE]+)",
    "alive": r"Mean episode rew_alive:\s*([-+0-9.eE]+)",
    "actor_loss": r"actor_loss:\s*([-+0-9.eE]+)",
    "qf_loss": r"qf_loss:\s*([-+0-9.eE]+)",
    "qf_max": r"qf_max:\s*([-+0-9.eE]+)",
    "qf_min": r"qf_min:\s*([-+0-9.eE]+)",
    "alpha_loss": r"alpha_loss:\s*([-+0-9.eE]+)",
    "alpha_value": r"alpha_value:\s*([-+0-9.eE]+)",
    "policy_entropy": r"policy_entropy:\s*([-+0-9.eE]+)",
    "action_std": r"action_std:\s*([-+0-9.eE]+)",
    "env_rewards": r"env_rewards:\s*([-+0-9.eE]+)",
    "action_clip_frac": r"Env/action_clip_frac:\s*([-+0-9.eE]+)",
}

POSITIVE_CV_METRICS = {
    "mean_reward", "mean_episode_length", "env_average_episode_length",
    "tracking_lin_vel", "tracking_ang_vel", "alive", "action_std"
}

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def parse_segment(spec):
    # NAME:PATH:MIN_EXCLUSIVE:MAX_INCLUSIVE
    parts = spec.split(":")
    if len(parts) < 4:
        raise ValueError("segment must be NAME:PATH:MIN_EXCLUSIVE:MAX_INCLUSIVE")
    name = parts[0]
    min_s = parts[-2]
    max_s = parts[-1]
    path = ":".join(parts[1:-2])
    lo = int(min_s) if min_s else None
    hi = int(max_s) if max_s else None
    return name, Path(path), lo, hi

def parse_log(path, segment):
    text = ANSI_RE.sub("", path.read_text(errors="replace"))
    matches = list(ITER_RE.finditer(text))
    rows = []
    for i, m in enumerate(matches):
        start = m.start()
        end = matches[i+1].start() if i+1 < len(matches) else len(text)
        block = text[start:end]
        row = {"segment": segment, "iteration": int(m.group(1)), "target_iteration": int(m.group(2))}
        for name, pattern in METRICS.items():
            found = re.search(pattern, block)
            row[name] = float(found.group(1)) if found else None
        rows.append(row)
    return rows

def finite(rows, metric):
    vals = [r.get(metric) for r in rows]
    return [float(v) for v in vals if v is not None and math.isfinite(float(v))]

def describe(rows, metric):
    vals = finite(rows, metric)
    if not vals:
        return {k: None for k in ("mean", "sd", "median", "min", "max", "cv")}
    mean = statistics.fmean(vals)
    sd = statistics.pstdev(vals) if len(vals) > 1 else 0.0
    cv = None
    if metric in POSITIVE_CV_METRICS and mean > 1e-12 and min(vals) >= 0:
        cv = sd / mean
    return {
        "mean": mean,
        "sd": sd,
        "median": statistics.median(vals),
        "min": min(vals),
        "max": max(vals),
        "cv": cv,
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--segment", action="append", required=True,
                    help="NAME:PATH:MIN_EXCLUSIVE:MAX_INCLUSIVE")
    ap.add_argument("--out-prefix", required=True, type=Path)
    ap.add_argument("--first-checkpoint", type=int, default=5000)
    ap.add_argument("--last-checkpoint", type=int, default=80000)
    ap.add_argument("--checkpoint-interval", type=int, default=5000)
    ap.add_argument("--window", type=int, default=500)
    ap.add_argument("--expected-log-interval", type=int, default=10)
    args = ap.parse_args()

    args.out_prefix.parent.mkdir(parents=True, exist_ok=True)
    canonical = []
    provenance_segments = []

    for spec in args.segment:
        name, path, lo, hi = parse_segment(spec)
        if not path.is_file():
            raise FileNotFoundError(path)
        parsed = parse_log(path, name)
        selected = [
            r for r in parsed
            if (lo is None or r["iteration"] > lo)
            and (hi is None or r["iteration"] <= hi)
        ]
        canonical.extend(selected)
        provenance_segments.append({
            "name": name, "path": str(path), "min_exclusive": lo,
            "max_inclusive": hi, "parsed_rows": len(parsed),
            "selected_rows": len(selected), "sha256": sha256(path)
        })

    canonical.sort(key=lambda r: r["iteration"])
    iterations = [r["iteration"] for r in canonical]
    if len(iterations) != len(set(iterations)):
        raise AssertionError("duplicate iterations in canonical series")

    ts_path = Path(str(args.out_prefix) + "_training_timeseries.csv")
    sm_path = Path(str(args.out_prefix) + "_checkpoint_summary.csv")
    pr_path = Path(str(args.out_prefix) + "_provenance.json")

    ts_fields = ["segment", "iteration", "target_iteration", *METRICS.keys()]
    with ts_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=ts_fields)
        w.writeheader()
        w.writerows(canonical)

    checkpoints = range(args.first_checkpoint, args.last_checkpoint + 1, args.checkpoint_interval)
    expected_samples = args.window // args.expected_log_interval
    summary = []
    for step in checkpoints:
        window_rows = [r for r in canonical if step - args.window < r["iteration"] <= step]
        if len(window_rows) != expected_samples:
            raise AssertionError(
                f"checkpoint={step}: expected {expected_samples} rows, got {len(window_rows)}"
            )
        row = {
            "step": step,
            "window_start_exclusive": step - args.window,
            "window_end_inclusive": step,
            "samples": len(window_rows),
        }
        for metric in METRICS:
            stats = describe(window_rows, metric)
            for stat, value in stats.items():
                row[f"{metric}_{stat}_{args.window}"] = value
        summary.append(row)

    fields = list(summary[0].keys())
    with sm_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(summary)

    provenance = {
        "segments": provenance_segments,
        "window_definition": f"checkpoint - {args.window} < iteration <= checkpoint",
        "expected_log_interval": args.expected_log_interval,
        "expected_samples_per_window": expected_samples,
        "statistics": {
            "sd": "population standard deviation",
            "median": "ordinary sample median",
            "cv": "sd/mean only for non-negative, positive-mean metrics",
        },
        "timeseries": str(ts_path),
        "summary": str(sm_path),
    }
    pr_path.write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")

    print(f"canonical_rows={len(canonical)}")
    print(f"checkpoint_rows={len(summary)}")
    print(f"timeseries={ts_path}")
    print(f"summary={sm_path}")
    print(f"provenance={pr_path}")
    print("TRAINING_EXTRACTION=PASS")

if __name__ == "__main__":
    main()
