#!/usr/bin/env python3

"""
HOLOHI Stage 5A

Static, read-only audit of the HoloSoma Classic MuJoCo deployment
interface.

Purpose:
- identify deployment/run-policy entrypoints;
- identify ONNX Runtime inference locations;
- identify command generation;
- identify control-loop timing;
- locate access to base velocity/orientation;
- locate joint/action state;
- locate feet/body position access;
- locate termination/fall logic;
- expose CLI arguments relevant to deterministic deployment.

This does NOT execute a policy or simulation and does not modify
HoloSoma source.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path


EXCLUDED_DIRS = {
    ".git",
    ".venv",
    "__pycache__",
    "logs",
    "outputs",
    "analysis",
    "build",
    "dist",
}


SEARCH_GROUPS = {
    "entrypoint": [
        "run_policy",
        "run_sim",
        "__main__",
        "argparse",
        "ArgumentParser",
    ],

    "mujoco": [
        "mujoco",
        "MjModel",
        "MjData",
        "mj_step",
        "qpos",
        "qvel",
    ],

    "onnx": [
        "onnxruntime",
        "InferenceSession",
        ".onnx",
        "session.run",
    ],

    "command": [
        "command",
        "commands",
        "cmd_vx",
        "cmd_vy",
        "cmd_wz",
        "lin_vel_x",
        "lin_vel_y",
        "ang_vel_yaw",
    ],

    "base_velocity": [
        "base_lin_vel",
        "base_ang_vel",
        "root_lin_vel",
        "root_ang_vel",
        "linear_velocity",
        "angular_velocity",
    ],

    "orientation": [
        "roll",
        "pitch",
        "quat",
        "quaternion",
        "projected_gravity",
        "base_height",
    ],

    "joint_state": [
        "dof_pos",
        "dof_vel",
        "joint_pos",
        "joint_vel",
        "qpos",
        "qvel",
    ],

    "action": [
        "action",
        "actions",
        "action_scale",
        "default_dof_pos",
        "target_q",
        "pd_target",
        "torque",
    ],

    "feet": [
        "foot",
        "feet",
        "ankle",
        "body_pos",
        "xpos",
    ],

    "termination": [
        "termination",
        "terminate",
        "fall",
        "done",
        "reset",
    ],

    "timing": [
        "control_decimation",
        "decimation",
        "timestep",
        "time_step",
        "control_dt",
        "self.dt",
        "sim.dt",
        "sleep",
    ],
}


CLI_PATTERN = re.compile(
    r"""add_argument\s*\(\s*["'](--[^"']+)["']"""
)


def source_files(repo: Path):
    for path in repo.rglob("*.py"):

        try:
            relative = path.relative_to(repo)
        except ValueError:
            continue

        if any(
            part in EXCLUDED_DIRS
            for part in relative.parts
        ):
            continue

        yield path


def contexts(lines, indices, radius=3):
    blocks = []

    consumed = set()

    for index in sorted(indices):

        if index in consumed:
            continue

        start = max(
            0,
            index - radius,
        )

        end = min(
            len(lines),
            index + radius + 1,
        )

        for i in range(start, end):
            consumed.add(i)

        text = "\n".join(
            f"{i + 1}: {lines[i]}"
            for i in range(start, end)
        )

        blocks.append({
            "start_line":
                start + 1,

            "end_line":
                end,

            "text":
                text,
        })

    return blocks


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--repo",
        required=True,
        type=Path,
    )

    parser.add_argument(
        "--out-dir",
        required=True,
        type=Path,
    )

    args = parser.parse_args()

    repo = args.repo.resolve()
    out = args.out_dir.resolve()

    if not repo.is_dir():
        raise FileNotFoundError(repo)

    out.mkdir(
        parents=True,
        exist_ok=True,
    )

    records = []

    cli_rows = []

    candidate_scores = defaultdict(int)

    for path in source_files(repo):

        try:
            lines = path.read_text(
                encoding="utf-8",
                errors="replace",
            ).splitlines()

        except OSError:
            continue

        text_lower = "\n".join(
            lines
        ).lower()

        # CLI arguments.
        for line_number, line in enumerate(
            lines,
            start=1,
        ):
            for match in CLI_PATTERN.finditer(line):
                cli_rows.append({
                    "file":
                        str(path),

                    "line":
                        line_number,

                    "option":
                        match.group(1),

                    "source":
                        line.strip(),
                })

        # Search signal categories.
        for group, terms in SEARCH_GROUPS.items():

            indices = set()

            matched_terms = set()

            for index, line in enumerate(lines):

                lower = line.lower()

                for term in terms:
                    if term.lower() in lower:
                        indices.add(index)
                        matched_terms.add(term)

            if not indices:
                continue

            score = len(indices)

            if group in {
                "entrypoint",
                "mujoco",
                "onnx",
                "command",
            }:
                candidate_scores[
                    str(path)
                ] += score * 3
            else:
                candidate_scores[
                    str(path)
                ] += score

            records.append({
                "file":
                    str(path),

                "group":
                    group,

                "matched_terms":
                    sorted(
                        matched_terms
                    ),

                "match_count":
                    len(indices),

                "contexts":
                    contexts(
                        lines,
                        indices,
                    ),
            })

    # Filename-based candidate boost.
    for path in source_files(repo):

        name = path.name.lower()

        if name in {
            "run_policy.py",
            "run_sim.py",
        }:
            candidate_scores[
                str(path)
            ] += 100

        if (
            "mujoco" in name
            or "deploy" in name
            or "policy" in name
        ):
            candidate_scores[
                str(path)
            ] += 15

    ranked = sorted(
        (
            {
                "file":
                    file,

                "score":
                    score,
            }
            for file, score
            in candidate_scores.items()
        ),
        key=lambda row: (
            -row["score"],
            row["file"],
        ),
    )

    json_path = (
        out
        / "deployment_interface_audit.json"
    )

    report_path = (
        out
        / "deployment_interface_audit.md"
    )

    context_path = (
        out
        / "deployment_signal_source_contexts.txt"
    )

    cli_path = (
        out
        / "deployment_cli_options.txt"
    )

    json_path.write_text(
        json.dumps(
            {
                "repo":
                    str(repo),

                "search_groups":
                    SEARCH_GROUPS,

                "ranked_candidate_files":
                    ranked,

                "cli_arguments":
                    cli_rows,

                "matches":
                    records,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    with report_path.open(
        "w",
        encoding="utf-8",
    ) as f:

        f.write(
            "# Classic MuJoCo deployment interface audit\n\n"
        )

        f.write(
            "## Ranked candidate source files\n\n"
        )

        f.write(
            "| Rank | Score | File |\n"
        )

        f.write(
            "|---:|---:|---|\n"
        )

        for rank, row in enumerate(
            ranked[:30],
            start=1,
        ):
            f.write(
                f"| {rank} "
                f"| {row['score']} "
                f"| `{row['file']}` |\n"
            )

        f.write(
            "\n## CLI options\n\n"
        )

        for row in cli_rows:
            f.write(
                f"- `{row['option']}` "
                f"— `{row['file']}:{row['line']}`\n"
            )

        f.write(
            "\n## Signal groups\n\n"
        )

        for group in SEARCH_GROUPS:

            matching = [
                record
                for record in records
                if record["group"] == group
            ]

            f.write(
                f"### {group}\n\n"
            )

            if not matching:
                f.write(
                    "No source match found.\n\n"
                )
                continue

            matching.sort(
                key=lambda row: (
                    -row["match_count"],
                    row["file"],
                )
            )

            for record in matching[:15]:
                f.write(
                    f"- `{record['file']}` "
                    f"({record['match_count']} matches; "
                    f"{', '.join(record['matched_terms'])})\n"
                )

            f.write("\n")

    with context_path.open(
        "w",
        encoding="utf-8",
    ) as f:

        for record in records:

            f.write(
                "=" * 90
                + "\n"
            )

            f.write(
                f"group={record['group']}\n"
            )

            f.write(
                f"file={record['file']}\n"
            )

            f.write(
                "terms="
                + ",".join(
                    record[
                        "matched_terms"
                    ]
                )
                + "\n"
            )

            for block in record[
                "contexts"
            ]:

                f.write(
                    "-" * 70
                    + "\n"
                )

                f.write(
                    block["text"]
                    + "\n"
                )

    with cli_path.open(
        "w",
        encoding="utf-8",
    ) as f:

        for row in sorted(
            cli_rows,
            key=lambda row: (
                row["file"],
                row["line"],
                row["option"],
            ),
        ):
            f.write(
                f"{row['file']}:{row['line']} "
                f"{row['option']} "
                f"| {row['source']}\n"
            )

    print(
        "===== RANKED DEPLOYMENT CANDIDATES ====="
    )

    for rank, row in enumerate(
        ranked[:20],
        start=1,
    ):
        print(
            f"{rank:2d} | "
            f"score={row['score']:4d} | "
            f"{row['file']}"
        )

    print()
    print(
        "===== RELEVANT CLI OPTIONS ====="
    )

    interesting = (
        "policy",
        "model",
        "onnx",
        "command",
        "velocity",
        "vx",
        "vy",
        "yaw",
        "headless",
        "duration",
        "time",
        "seed",
    )

    shown = 0

    for row in cli_rows:

        option = (
            row["option"].lower()
        )

        if any(
            term in option
            for term in interesting
        ):
            print(
                f"{row['option']} | "
                f"{row['file']}:{row['line']}"
            )

            shown += 1

    if shown == 0:
        print("NONE")

    print()
    print(
        "===== SIGNAL GROUP SUMMARY ====="
    )

    for group in SEARCH_GROUPS:

        matching = [
            record
            for record in records
            if record["group"] == group
        ]

        total_matches = sum(
            row["match_count"]
            for row in matching
        )

        print(
            f"{group:15s} "
            f"files={len(matching):3d} "
            f"matches={total_matches:4d}"
        )

    print()
    print(
        f"report={report_path}"
    )

    print(
        f"contexts={context_path}"
    )

    print(
        f"cli={cli_path}"
    )

    print(
        f"json={json_path}"
    )

    print()
    print(
        "DEPLOYMENT_INTERFACE_AUDIT=PASS"
    )


if __name__ == "__main__":
    main()
