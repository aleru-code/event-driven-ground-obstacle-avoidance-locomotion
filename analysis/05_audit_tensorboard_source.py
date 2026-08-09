#!/usr/bin/env python3

"""
HOLOHI Stage 2C
Audit a TensorBoard event file as a reproducible training-metric source.

Read-only with respect to the TensorBoard file.

Outputs:
- tensorboard_tag_inventory.csv
- tensorboard_tag_inventory.json
- tensorboard_metric_mapping_candidates.md
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import statistics

from collections import Counter
from pathlib import Path


EXPECTED = {
    "mean_reward": [
        "mean_reward",
        "mean reward",
    ],

    "mean_episode_length": [
        "mean_episode_length",
        "mean episode length",
    ],

    "env_average_episode_length": [
        "average_episode_length",
        "env/average_episode_length",
    ],

    "tracking_lin_vel": [
        "tracking_lin_vel",
        "rew_tracking_lin_vel",
    ],

    "tracking_ang_vel": [
        "tracking_ang_vel",
        "rew_tracking_ang_vel",
    ],

    "penalty_ang_vel_xy": [
        "penalty_ang_vel_xy",
        "rew_penalty_ang_vel_xy",
    ],

    "penalty_orientation": [
        "penalty_orientation",
        "rew_penalty_orientation",
    ],

    "penalty_action_rate": [
        "penalty_action_rate",
        "rew_penalty_action_rate",
    ],

    "feet_phase": [
        "feet_phase",
        "rew_feet_phase",
    ],

    "pose": [
        "rew_pose",
        "pose",
    ],

    "penalty_close_feet_xy": [
        "penalty_close_feet_xy",
        "rew_penalty_close_feet_xy",
    ],

    "penalty_feet_ori": [
        "penalty_feet_ori",
        "rew_penalty_feet_ori",
    ],

    "alive": [
        "rew_alive",
        "alive",
    ],

    "actor_loss": [
        "actor_loss",
    ],

    "qf_loss": [
        "qf_loss",
    ],

    "qf_max": [
        "qf_max",
    ],

    "qf_min": [
        "qf_min",
    ],

    "alpha_loss": [
        "alpha_loss",
    ],

    "alpha_value": [
        "alpha_value",
        "alpha",
    ],

    "policy_entropy": [
        "policy_entropy",
        "entropy",
    ],

    "action_std": [
        "action_std",
    ],

    "env_rewards": [
        "env_rewards",
    ],

    "action_clip_frac": [
        "action_clip_frac",
    ],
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


def normalize(text):
    return re.sub(
        r"[^a-z0-9]+",
        "_",
        text.lower(),
    ).strip("_")


def score_match(tag, aliases):
    normalized_tag = normalize(tag)

    best = 0

    for alias in aliases:
        normalized_alias = normalize(alias)

        if normalized_tag == normalized_alias:
            best = max(best, 100)

        elif (
            normalized_tag.endswith(
                "_" + normalized_alias
            )
            or normalized_tag.startswith(
                normalized_alias + "_"
            )
        ):
            best = max(best, 90)

        elif normalized_alias in normalized_tag:
            best = max(best, 75)

        else:
            parts = [
                part
                for part in normalized_alias.split("_")
                if len(part) > 2
            ]

            if parts:
                overlap = sum(
                    part in normalized_tag
                    for part in parts
                )

                best = max(
                    best,
                    int(
                        50
                        * overlap
                        / len(parts)
                    ),
                )

    return best


def step_stats(steps):
    if not steps:
        return {
            "count": 0,
            "unique_steps": 0,
            "first_step": None,
            "last_step": None,
            "median_step_delta": None,
            "mode_step_delta": None,
            "mode_step_delta_fraction": None,
        }

    unique = sorted(set(steps))

    deltas = [
        b - a
        for a, b in zip(
            unique,
            unique[1:],
        )
        if b > a
    ]

    if deltas:
        counts = Counter(deltas)

        mode_delta, mode_count = (
            counts.most_common(1)[0]
        )

        median_delta = (
            statistics.median(deltas)
        )

        mode_fraction = (
            mode_count
            / len(deltas)
        )

    else:
        mode_delta = None
        median_delta = None
        mode_fraction = None

    return {
        "count": len(steps),
        "unique_steps": len(unique),
        "first_step": min(steps),
        "last_step": max(steps),
        "median_step_delta": median_delta,
        "mode_step_delta": mode_delta,
        "mode_step_delta_fraction": mode_fraction,
    }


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

    try:
        from tensorboard.backend.event_processing.event_accumulator import (
            EventAccumulator,
        )

    except ImportError as exc:
        raise RuntimeError(
            "TensorBoard Python package is not available "
            "inside the selected Python environment."
        ) from exc

    accumulator = EventAccumulator(
        str(event_file),
        size_guidance={
            "scalars": 0,
            "tensors": 0,
            "histograms": 0,
            "images": 0,
            "audio": 0,
        },
    )

    accumulator.Reload()

    tags = accumulator.Tags()

    records = []

    scalar_tags = sorted(
        tags.get("scalars", [])
    )

    tensor_tags = sorted(
        tags.get("tensors", [])
    )

    for tag in scalar_tags:
        events = accumulator.Scalars(
            tag
        )

        stats = step_stats(
            [
                int(event.step)
                for event in events
            ]
        )

        values = [
            float(event.value)
            for event in events
            if math.isfinite(
                float(event.value)
            )
        ]

        records.append({
            "type": "scalar",
            "tag": tag,
            **stats,

            "finite_values":
                len(values),

            "value_min":
                min(values)
                if values
                else None,

            "value_max":
                max(values)
                if values
                else None,
        })

    for tag in tensor_tags:
        events = accumulator.Tensors(
            tag
        )

        stats = step_stats(
            [
                int(event.step)
                for event in events
            ]
        )

        records.append({
            "type": "tensor",
            "tag": tag,
            **stats,
            "finite_values": None,
            "value_min": None,
            "value_max": None,
        })

    inventory_csv = (
        out_dir
        / "tensorboard_tag_inventory.csv"
    )

    inventory_json = (
        out_dir
        / "tensorboard_tag_inventory.json"
    )

    mapping_md = (
        out_dir
        / "tensorboard_metric_mapping_candidates.md"
    )

    columns = [
        "type",
        "tag",
        "count",
        "unique_steps",
        "first_step",
        "last_step",
        "median_step_delta",
        "mode_step_delta",
        "mode_step_delta_fraction",
        "finite_values",
        "value_min",
        "value_max",
    ]

    with inventory_csv.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=columns,
        )

        writer.writeheader()
        writer.writerows(records)

    all_tags = (
        scalar_tags
        + tensor_tags
    )

    mappings = {}

    for metric, aliases in EXPECTED.items():

        ranked = sorted(
            (
                {
                    "tag": tag,
                    "score":
                        score_match(
                            tag,
                            aliases,
                        ),
                }
                for tag in all_tags
            ),
            key=lambda row: (
                -row["score"],
                row["tag"],
            ),
        )

        mappings[metric] = [
            row
            for row in ranked
            if row["score"] > 0
        ][:8]

    payload = {
        "event_file":
            str(event_file),

        "event_file_size_bytes":
            event_file.stat().st_size,

        "event_file_sha256":
            sha256(event_file),

        "scalar_tags":
            scalar_tags,

        "tensor_tags":
            tensor_tags,

        "inventory":
            records,

        "mapping_candidates":
            mappings,
    }

    inventory_json.write_text(
        json.dumps(
            payload,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    with mapping_md.open(
        "w",
        encoding="utf-8",
    ) as f:

        f.write(
            "# TensorBoard metric mapping audit\n\n"
        )

        f.write(
            f"- Event file: `{event_file}`\n"
        )

        f.write(
            f"- SHA256: "
            f"`{payload['event_file_sha256']}`\n"
        )

        f.write(
            f"- Scalar tags: "
            f"{len(scalar_tags)}\n"
        )

        f.write(
            f"- Tensor tags: "
            f"{len(tensor_tags)}\n\n"
        )

        f.write(
            "## Scalar tag coverage\n\n"
        )

        f.write(
            "| Tag | Count | First | Last | "
            "Mode Δstep | Mode fraction |\n"
        )

        f.write(
            "|---|---:|---:|---:|---:|---:|\n"
        )

        for row in records:

            if row["type"] != "scalar":
                continue

            fraction = (
                row[
                    "mode_step_delta_fraction"
                ]
            )

            fraction_text = (
                f"{fraction:.3f}"
                if fraction is not None
                else ""
            )

            f.write(
                f"| `{row['tag']}` "
                f"| {row['count']} "
                f"| {row['first_step']} "
                f"| {row['last_step']} "
                f"| {row['mode_step_delta']} "
                f"| {fraction_text} |\n"
            )

        f.write(
            "\n## Expected metric mapping candidates\n\n"
        )

        for metric, candidates in mappings.items():

            f.write(
                f"### `{metric}`\n\n"
            )

            if not candidates:
                f.write(
                    "No candidate tag found.\n\n"
                )
                continue

            f.write(
                "| Candidate tag | Match score |\n"
            )

            f.write(
                "|---|---:|\n"
            )

            for candidate in candidates:
                f.write(
                    f"| `{candidate['tag']}` "
                    f"| {candidate['score']} |\n"
                )

            f.write("\n")

    print(
        "===== TENSORBOARD SOURCE AUDIT ====="
    )

    print(
        f"event_file={event_file}"
    )

    print(
        f"size_bytes="
        f"{event_file.stat().st_size}"
    )

    print(
        f"sha256="
        f"{payload['event_file_sha256']}"
    )

    print(
        f"scalar_tags="
        f"{len(scalar_tags)}"
    )

    print(
        f"tensor_tags="
        f"{len(tensor_tags)}"
    )

    print()
    print(
        "===== SCALAR TAG COVERAGE ====="
    )

    for row in records:

        if row["type"] != "scalar":
            continue

        fraction = (
            row[
                "mode_step_delta_fraction"
            ]
        )

        fraction_text = (
            f"{fraction:.3f}"
            if fraction is not None
            else "NA"
        )

        print(
            f"tag={row['tag']} "
            f"| count={row['count']} "
            f"| first={row['first_step']} "
            f"| last={row['last_step']} "
            f"| mode_delta="
            f"{row['mode_step_delta']} "
            f"| mode_fraction="
            f"{fraction_text}"
        )

    print()
    print(
        "===== EXPECTED METRIC BEST MATCHES ====="
    )

    for metric, candidates in mappings.items():

        if candidates:
            candidate = candidates[0]

            print(
                f"{metric} -> "
                f"{candidate['tag']} "
                f"| score="
                f"{candidate['score']}"
            )

        else:
            print(
                f"{metric} -> NONE"
            )

    print()
    print(
        f"inventory_csv="
        f"{inventory_csv}"
    )

    print(
        f"inventory_json="
        f"{inventory_json}"
    )

    print(
        f"mapping_md="
        f"{mapping_md}"
    )

    print(
        "TENSORBOARD_METRIC_SOURCE_AUDIT=PASS"
    )


if __name__ == "__main__":
    main()
