#!/usr/bin/env python3
import argparse
import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path

REQUIRED = [
    "timestamp", "trial_id", "policy_name", "checkpoint", "control_step",
    "cmd_vx", "cmd_vy", "cmd_wz",
    "actual_vx", "actual_vy", "actual_wz",
    "base_roll", "base_pitch", "base_height",
    "left_hip_roll", "right_hip_roll",
    "left_foot_y", "right_foot_y",
    "foot_lateral_separation", "fall_flag",
]

def as_float(row, key):
    return float(row[key])

def rms(vals):
    return math.sqrt(sum(v*v for v in vals) / len(vals)) if vals else math.nan

def mae(vals):
    return sum(abs(v) for v in vals) / len(vals) if vals else math.nan

def mean(vals):
    return statistics.fmean(vals) if vals else math.nan

def pstdev(vals):
    return statistics.pstdev(vals) if len(vals) > 1 else (0.0 if vals else math.nan)

def percentile(vals, p):
    if not vals:
        return math.nan
    s = sorted(vals)
    if len(s) == 1:
        return s[0]
    pos = (len(s)-1) * p
    lo, hi = math.floor(pos), math.ceil(pos)
    if lo == hi:
        return s[lo]
    return s[lo] * (hi-pos) + s[hi] * (pos-lo)

def integrate(vals, times):
    if len(vals) < 2:
        return 0.0
    total = 0.0
    t0 = times[0]
    for i in range(1, len(vals)):
        dt = times[i] - times[i-1]
        total += 0.5 * (vals[i] + vals[i-1]) * dt
    return total

def trial_metrics(rows):
    rows = sorted(rows, key=lambda r: float(r["timestamp"]))
    t = [as_float(r, "timestamp") for r in rows]
    ex = [as_float(r, "cmd_vx") - as_float(r, "actual_vx") for r in rows]
    ey = [as_float(r, "cmd_vy") - as_float(r, "actual_vy") for r in rows]
    ew = [as_float(r, "cmd_wz") - as_float(r, "actual_wz") for r in rows]

    out = {
        "policy_name": rows[0]["policy_name"],
        "checkpoint": rows[0]["checkpoint"],
        "trial_id": rows[0]["trial_id"],
        "duration_s": t[-1] - t[0] if len(t) > 1 else 0.0,
        "vx_rmse": rms(ex), "vx_mae": mae(ex),
        "vy_rmse": rms(ey), "vy_mae": mae(ey),
        "wz_rmse": rms(ew), "wz_mae": mae(ew),
        "vx_iae": integrate([abs(v) for v in ex], t),
        "vx_ise": integrate([v*v for v in ex], t),
        "vx_itae": integrate([(ti-t[0])*abs(e) for ti, e in zip(t, ex)], t),
        "base_roll_rms": rms([as_float(r, "base_roll") for r in rows]),
        "base_pitch_rms": rms([as_float(r, "base_pitch") for r in rows]),
        "base_height_std": pstdev([as_float(r, "base_height") for r in rows]),
        "left_hip_roll_abs_mean": mean([abs(as_float(r, "left_hip_roll")) for r in rows]),
        "right_hip_roll_abs_mean": mean([abs(as_float(r, "right_hip_roll")) for r in rows]),
        "left_hip_roll_abs_p95": percentile([abs(as_float(r, "left_hip_roll")) for r in rows], 0.95),
        "right_hip_roll_abs_p95": percentile([abs(as_float(r, "right_hip_roll")) for r in rows], 0.95),
        "stance_mean": mean([as_float(r, "foot_lateral_separation") for r in rows]),
        "stance_p95": percentile([as_float(r, "foot_lateral_separation") for r in rows], 0.95),
        "fall_count": sum(int(float(r["fall_flag"])) != 0 for r in rows),
    }

    action_cols = sorted(
        [k for k in rows[0] if k.startswith("action_") and k[7:].isdigit()],
        key=lambda k: int(k.split("_")[1])
    )
    if action_cols:
        actions = [[as_float(r, c) for c in action_cols] for r in rows]
        norms = [math.sqrt(sum(v*v for v in a)) for a in actions]
        out["action_rms"] = rms(norms)
        out["peak_action_norm"] = max(norms)
        tv = 0.0
        rate_sq = []
        for i in range(1, len(actions)):
            d = [actions[i][j] - actions[i-1][j] for j in range(len(action_cols))]
            dn = math.sqrt(sum(v*v for v in d))
            tv += dn
            dt = t[i] - t[i-1]
            if dt > 0:
                rate_sq.append((dn/dt)**2)
        out["action_total_variation"] = tv
        out["action_rate_rms"] = math.sqrt(mean(rate_sq)) if rate_sq else math.nan
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--telemetry", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    with args.telemetry.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise RuntimeError("telemetry is empty")
    missing = [c for c in REQUIRED if c not in rows[0]]
    if missing:
        raise KeyError(f"missing telemetry columns: {missing}")

    groups = defaultdict(list)
    for r in rows:
        groups[(r["policy_name"], r["checkpoint"], r["trial_id"])].append(r)

    trials = [trial_metrics(g) for g in groups.values()]
    trial_path = args.out_dir / "deployment_trial_metrics.csv"
    fields = sorted({k for r in trials for k in r})
    with trial_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(trials)

    # Policy-level descriptive aggregation across trials.
    pgroup = defaultdict(list)
    for r in trials:
        pgroup[(r["policy_name"], r["checkpoint"])].append(r)
    policies = []
    id_fields = {"policy_name", "checkpoint", "trial_id"}
    numeric_fields = [k for k in fields if k not in id_fields]
    for (policy, checkpoint), rs in sorted(pgroup.items()):
        out = {"policy_name": policy, "checkpoint": checkpoint, "n_trials": len(rs)}
        for k in numeric_fields:
            vals = [float(r[k]) for r in rs if r.get(k) not in (None, "") and math.isfinite(float(r[k]))]
            if vals:
                out[f"{k}_mean"] = mean(vals)
                out[f"{k}_sd"] = pstdev(vals)
                out[f"{k}_median"] = statistics.median(vals)
        policies.append(out)

    policy_path = args.out_dir / "deployment_policy_summary.csv"
    pfields = sorted({k for r in policies for k in r})
    with policy_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=pfields)
        w.writeheader()
        w.writerows(policies)

    print(f"trial_metrics={trial_path}")
    print(f"policy_summary={policy_path}")
    print(f"trials={len(trials)}")
    print("CONTROL_METRICS=PASS")

if __name__ == "__main__":
    main()
