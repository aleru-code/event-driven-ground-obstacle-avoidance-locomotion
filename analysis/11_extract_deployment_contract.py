#!/usr/bin/env python3

"""
HOLOHI Stage 5B

Read-only targeted extraction of the Classic MuJoCo + ONNX
deployment contract.

The objective is to determine exactly how to:
- launch Classic MuJoCo;
- access simulator time and control cadence;
- access base pose/velocity;
- access joint positions and velocities;
- identify left/right hip-roll joints;
- access foot/body positions;
- inject vx/vy/wz commands;
- execute ONNX inference;
- obtain the 29 policy actions;
- identify action scaling / PD target flow;
- identify termination/fall information.

No simulator or policy is executed.
No HoloSoma source file is modified.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re

from pathlib import Path


TARGETS = [
    "src/holosoma/holosoma/run_sim.py",
    "src/holosoma/holosoma/config_types/run_sim.py",
    "src/holosoma/holosoma/utils/sim_utils.py",

    "src/holosoma/holosoma/simulator/mujoco/mujoco.py",
    "src/holosoma/holosoma/simulator/mujoco/backends/base.py",
    "src/holosoma/holosoma/simulator/mujoco/backends/classic_backend.py",
    "src/holosoma/holosoma/simulator/mujoco/command_registry.py",

    "src/holosoma_inference/holosoma_inference/run_policy.py",
    "src/holosoma_inference/holosoma_inference/policies/base.py",
    "src/holosoma_inference/holosoma_inference/policies/locomotion.py",

    "src/holosoma/holosoma/managers/observation/terms/locomotion.py",
    "src/holosoma/holosoma/managers/command/terms/locomotion.py",
    "src/holosoma/holosoma/managers/action/terms/joint_control.py",
    "src/holosoma/holosoma/managers/termination/terms/locomotion.py",

    "src/holosoma/holosoma/config_values/robot.py",
    "src/holosoma_inference/holosoma_inference/config/config_values/robot.py",
    "src/holosoma_inference/holosoma_inference/config/config_values/observation.py",
]


GROUPS = {
    "launch_and_config": [
        "main(",
        "run_sim",
        "parse_args",
        "hydra",
        "config",
        "simulator",
        "backend",
        "classic",
    ],

    "onnx_inference": [
        "InferenceSession",
        "onnxruntime",
        "session.run",
        "session.get_inputs",
        "session.get_outputs",
        ".onnx",
        "policy_path",
        "action",
    ],

    "commands": [
        "command",
        "commands",
        "lin_vel_x",
        "lin_vel_y",
        "ang_vel_yaw",
        "velocity_commands",
        "cmd",
    ],

    "base_state": [
        "base_lin_vel",
        "base_ang_vel",
        "root_lin_vel",
        "root_ang_vel",
        "root_state",
        "root_pos",
        "root_quat",
        "qpos",
        "qvel",
    ],

    "joint_state": [
        "dof_pos",
        "dof_vel",
        "joint_pos",
        "joint_vel",
        "joint_names",
        "dof_names",
        "qpos",
        "qvel",
    ],

    "action_flow": [
        "action_scale",
        "processed_actions",
        "raw_actions",
        "default_dof_pos",
        "target",
        "pd",
        "torque",
        "ctrl",
    ],

    "feet_and_posture": [
        "hip_roll",
        "left_hip",
        "right_hip",
        "ankle",
        "foot",
        "feet",
        "body_pos",
        "body_names",
        "xpos",
    ],

    "timing": [
        "control_decimation",
        "decimation",
        "timestep",
        "time_step",
        "self.dt",
        "control_dt",
        "mj_step",
        "step(",
    ],

    "termination": [
        "terminate",
        "termination",
        "fall",
        "done",
        "reset_buf",
        "time_out",
        "illegal_contact",
        "bad_orientation",
    ],
}


FUNCTION_KEYWORDS = (
    "step",
    "run",
    "main",
    "update",
    "compute",
    "get",
    "set",
    "reset",
    "apply",
    "action",
    "observation",
    "command",
    "infer",
    "policy",
    "state",
    "root",
    "dof",
    "joint",
)


def sha256(path: Path) -> str:
    h = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(chunk)

    return h.hexdigest()


def signature(node):
    try:
        args = ast.unparse(node.args)
    except Exception:
        args = "..."

    prefix = (
        "async def"
        if isinstance(node, ast.AsyncFunctionDef)
        else "def"
    )

    return f"{prefix} {node.name}({args})"


def ast_definitions(path: Path):
    text = path.read_text(
        encoding="utf-8",
        errors="replace",
    )

    try:
        tree = ast.parse(text)
    except SyntaxError:
        return []

    result = []

    class Visitor(ast.NodeVisitor):
        def __init__(self):
            self.classes = []

        def visit_ClassDef(self, node):
            self.classes.append(node.name)

            result.append({
                "kind": "class",
                "name": ".".join(
                    self.classes
                ),
                "line": node.lineno,
                "end_line": getattr(
                    node,
                    "end_lineno",
                    node.lineno,
                ),
                "signature":
                    f"class {node.name}",
            })

            self.generic_visit(node)
            self.classes.pop()

        def visit_FunctionDef(self, node):
            full_name = ".".join(
                self.classes
                + [node.name]
            )

            if any(
                key in node.name.lower()
                for key in FUNCTION_KEYWORDS
            ):
                result.append({
                    "kind": "function",
                    "name": full_name,
                    "line": node.lineno,
                    "end_line": getattr(
                        node,
                        "end_lineno",
                        node.lineno,
                    ),
                    "signature":
                        signature(node),
                })

            self.generic_visit(node)

        def visit_AsyncFunctionDef(self, node):
            self.visit_FunctionDef(node)

    Visitor().visit(tree)

    return result


def context_blocks(
    lines,
    terms,
    radius=4,
    limit=25,
):
    hits = []

    for index, line in enumerate(lines):

        matched = [
            term
            for term in terms
            if term.lower()
            in line.lower()
        ]

        if matched:
            hits.append(
                (index, matched)
            )

    blocks = []

    used = set()

    for index, matched in hits:

        if len(blocks) >= limit:
            break

        if index in used:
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
            used.add(i)

        blocks.append({
            "match_line":
                index + 1,

            "matched_terms":
                matched,

            "start_line":
                start + 1,

            "end_line":
                end,

            "text":
                "\n".join(
                    f"{i + 1}: {lines[i]}"
                    for i in range(start, end)
                ),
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

    out.mkdir(
        parents=True,
        exist_ok=True,
    )

    files = []

    missing = []

    for rel in TARGETS:

        path = (
            repo / rel
        ).resolve()

        if not path.is_file():
            missing.append(rel)
            continue

        lines = path.read_text(
            encoding="utf-8",
            errors="replace",
        ).splitlines()

        groups = {}

        for group, terms in GROUPS.items():

            blocks = context_blocks(
                lines,
                terms,
            )

            if blocks:
                groups[group] = blocks

        files.append({
            "relative_path":
                rel,

            "path":
                str(path),

            "sha256":
                sha256(path),

            "size_bytes":
                path.stat().st_size,

            "definitions":
                ast_definitions(path),

            "groups":
                groups,
        })

    if missing:
        print(
            "WARNING | missing optional target files:"
        )

        for rel in missing:
            print(
                f"missing={rel}"
            )

    # --------------------------------------------------------
    # Machine readable output.
    # --------------------------------------------------------

    json_path = (
        out
        / "deployment_contract.json"
    )

    json_path.write_text(
        json.dumps(
            {
                "repo":
                    str(repo),

                "targets_found":
                    len(files),

                "targets_missing":
                    missing,

                "files":
                    files,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    # --------------------------------------------------------
    # Detailed source evidence.
    # --------------------------------------------------------

    evidence_path = (
        out
        / "deployment_contract_source_evidence.txt"
    )

    with evidence_path.open(
        "w",
        encoding="utf-8",
    ) as f:

        for record in files:

            f.write(
                "=" * 100
                + "\n"
            )

            f.write(
                f"FILE: "
                f"{record['path']}\n"
            )

            f.write(
                f"SHA256: "
                f"{record['sha256']}\n"
            )

            f.write(
                "=" * 100
                + "\n\n"
            )

            f.write(
                "DEFINITIONS\n"
            )

            for definition in record[
                "definitions"
            ]:
                f.write(
                    f"{definition['line']:5d} | "
                    f"{definition['signature']}\n"
                )

            f.write("\n")

            for group, blocks in record[
                "groups"
            ].items():

                f.write(
                    f"\n### {group}\n\n"
                )

                for block in blocks:

                    f.write(
                        "-" * 80
                        + "\n"
                    )

                    f.write(
                        f"match_line="
                        f"{block['match_line']} "
                        f"terms="
                        f"{','.join(block['matched_terms'])}\n"
                    )

                    f.write(
                        block["text"]
                        + "\n"
                    )

    # --------------------------------------------------------
    # Compact contract report.
    # --------------------------------------------------------

    report_path = (
        out
        / "deployment_contract_summary.md"
    )

    with report_path.open(
        "w",
        encoding="utf-8",
    ) as f:

        f.write(
            "# HoloSoma Classic MuJoCo deployment contract audit\n\n"
        )

        f.write(
            "This is a static source audit. "
            "No deployment was executed.\n\n"
        )

        f.write(
            "## Source artifacts\n\n"
        )

        f.write(
            "| File | SHA256 | Definitions | Signal groups |\n"
        )

        f.write(
            "|---|---|---:|---|\n"
        )

        for record in files:

            groups = ", ".join(
                record[
                    "groups"
                ].keys()
            )

            f.write(
                f"| `{record['relative_path']}` "
                f"| `{record['sha256']}` "
                f"| {len(record['definitions'])} "
                f"| {groups} |\n"
            )

        f.write(
            "\n## High-value definitions\n\n"
        )

        for record in files:

            defs = [
                d
                for d in record[
                    "definitions"
                ]
                if any(
                    key in d["name"].lower()
                    for key in (
                        "step",
                        "run",
                        "policy",
                        "action",
                        "command",
                        "state",
                        "root",
                        "dof",
                        "joint",
                        "reset",
                    )
                )
            ]

            if not defs:
                continue

            f.write(
                f"### `{record['relative_path']}`\n\n"
            )

            for d in defs[:40]:
                f.write(
                    f"- line {d['line']}: "
                    f"`{d['signature']}`\n"
                )

            f.write("\n")

    # --------------------------------------------------------
    # Console summary: intentionally compact.
    # --------------------------------------------------------

    print(
        "===== SOURCE FILE HASHES ====="
    )

    for record in files:

        print(
            f"{record['relative_path']} "
            f"| {record['sha256']}"
        )

    print()
    print(
        "===== HIGH-VALUE DEFINITIONS ====="
    )

    preferred_files = (
        "run_sim.py",
        "mujoco.py",
        "classic_backend.py",
        "run_policy.py",
        "policies/base.py",
        "policies/locomotion.py",
        "joint_control.py",
        "terms/locomotion.py",
    )

    for record in files:

        if not any(
            token
            in record[
                "relative_path"
            ]
            for token in preferred_files
        ):
            continue

        interesting = [
            d
            for d in record[
                "definitions"
            ]
            if d["kind"] == "function"
        ]

        if not interesting:
            continue

        print()
        print(
            f"FILE={record['relative_path']}"
        )

        for d in interesting[:30]:
            print(
                f"{d['line']:5d} | "
                f"{d['signature']}"
            )

    print()
    print(
        "===== CRITICAL SIGNAL MATCHES ====="
    )

    critical_groups = [
        "onnx_inference",
        "commands",
        "base_state",
        "joint_state",
        "action_flow",
        "feet_and_posture",
        "timing",
        "termination",
    ]

    preferred_tokens = (
        "run_policy.py",
        "policies/base.py",
        "policies/locomotion.py",
        "mujoco.py",
        "classic_backend.py",
        "command_registry.py",
        "observation/terms/locomotion.py",
        "command/terms/locomotion.py",
        "action/terms/joint_control.py",
        "termination/terms/locomotion.py",
        "config_values/robot.py",
    )

    for group in critical_groups:

        print()
        print(
            f"--- {group} ---"
        )

        shown = 0

        for record in files:

            if not any(
                token
                in record[
                    "relative_path"
                ]
                for token
                in preferred_tokens
            ):
                continue

            blocks = record[
                "groups"
            ].get(
                group,
                [],
            )

            for block in blocks[:3]:

                print()
                print(
                    f"FILE="
                    f"{record['relative_path']} "
                    f"LINE="
                    f"{block['match_line']}"
                )

                print(
                    block["text"]
                )

                shown += 1

                if shown >= 8:
                    break

            if shown >= 8:
                break

        if shown == 0:
            print(
                "NO_TARGETED_MATCH"
            )

    print()
    print(
        "===== OUTPUTS ====="
    )

    print(
        f"summary={report_path}"
    )

    print(
        f"evidence={evidence_path}"
    )

    print(
        f"json={json_path}"
    )

    print()
    print(
        "DEPLOYMENT_CONTRACT_EXTRACTION=PASS"
    )


if __name__ == "__main__":
    main()
