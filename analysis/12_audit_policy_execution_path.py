#!/usr/bin/env python3

"""
HOLOHI Stage 5C

Static audit of the exact policy -> environment -> action -> Classic MuJoCo
execution path.

Purpose:
1. determine how run_sim constructs the environment;
2. determine how evaluation loads PT/ONNX policies;
3. determine where policy observations are generated;
4. determine where actions are processed and applied;
5. determine where MuJoCo physics stepping occurs;
6. determine whether an existing evaluator already provides the correct
   Classic MuJoCo policy rollout path.

No policy or simulator is executed.
No source file is modified.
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
    "src/holosoma/holosoma/eval_agent.py",

    "src/holosoma/holosoma/utils/inference_helpers.py",
    "src/holosoma/holosoma/utils/sim_utils.py",

    "src/holosoma/holosoma/envs/base_task/base_task.py",
    "src/holosoma/holosoma/envs/locomotion/locomotion_manager.py",

    "src/holosoma/holosoma/managers/action/manager.py",
    "src/holosoma/holosoma/managers/action/terms/joint_control.py",

    "src/holosoma/holosoma/agents/fast_sac/fast_sac_agent.py",
    "src/holosoma/holosoma/agents/fast_sac/fast_sac.py",

    "src/holosoma/holosoma/simulator/mujoco/mujoco.py",
    "src/holosoma/holosoma/simulator/mujoco/backends/classic_backend.py",

    "src/holosoma_inference/holosoma_inference/run_policy.py",
    "src/holosoma_inference/holosoma_inference/policies/base.py",
    "src/holosoma_inference/holosoma_inference/policies/locomotion.py",
]


SEARCH_TERMS = [
    "run_simulation",
    "eval_agent",
    "model_path",
    "checkpoint",
    "onnx",
    "InferenceSession",
    "policy_act",
    "rl_inference",
    "actor_obs",
    "obs_buf",
    "get_observations",
    "actions",
    "process_actions",
    "apply_actions",
    "step(",
    "simulate_at_each_physics_step",
    "apply_torques_at_dof",
    "mj_step",
    "is_evaluating",
    "set_eval_mode",
]


INTERESTING_FUNCTION_NAMES = {
    "run_simulation",
    "main",
    "setup",
    "step",
    "policy_act",
    "rl_inference",
    "get_current_obs_buffer_dict",
    "process_actions",
    "apply_actions",
    "_compute_torques",
    "simulate_at_each_physics_step",
    "apply_torques_at_dof",
    "get_observations",
    "compute_observations",
    "_compute_observations",
    "run",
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


def read_lines(path):
    return path.read_text(
        encoding="utf-8",
        errors="replace",
    ).splitlines()


def get_definitions(path):
    text = path.read_text(
        encoding="utf-8",
        errors="replace",
    )

    try:
        tree = ast.parse(text)
    except SyntaxError:
        return []

    lines = text.splitlines()

    result = []

    class Visitor(ast.NodeVisitor):

        def __init__(self):
            self.stack = []

        def visit_ClassDef(self, node):
            self.stack.append(node.name)
            self.generic_visit(node)
            self.stack.pop()

        def _visit_function(self, node):

            if (
                node.name in INTERESTING_FUNCTION_NAMES
                or any(
                    token in node.name.lower()
                    for token in (
                        "eval",
                        "policy",
                        "action",
                        "observation",
                        "simulate",
                        "step",
                        "inference",
                        "checkpoint",
                        "model",
                    )
                )
            ):

                start = node.lineno
                end = getattr(
                    node,
                    "end_lineno",
                    node.lineno,
                )

                result.append({
                    "name":
                        ".".join(
                            self.stack
                            + [node.name]
                        ),

                    "start":
                        start,

                    "end":
                        end,

                    "source":
                        "\n".join(
                            f"{i + 1}: {lines[i]}"
                            for i in range(
                                start - 1,
                                end,
                            )
                        ),
                })

            self.generic_visit(node)

        def visit_FunctionDef(self, node):
            self._visit_function(node)

        def visit_AsyncFunctionDef(self, node):
            self._visit_function(node)

    Visitor().visit(tree)

    return result


def search_contexts(path):
    lines = read_lines(path)

    records = []

    for index, line in enumerate(lines):

        matched = [
            term
            for term in SEARCH_TERMS
            if term.lower()
            in line.lower()
        ]

        if not matched:
            continue

        start = max(
            0,
            index - 4,
        )

        end = min(
            len(lines),
            index + 5,
        )

        records.append({
            "line":
                index + 1,

            "terms":
                matched,

            "context":
                "\n".join(
                    f"{i + 1}: {lines[i]}"
                    for i in range(
                        start,
                        end,
                    )
                ),
        })

    return records


def repo_call_sites(repo, symbol):

    excluded = {
        ".git",
        ".venv",
        "logs",
        "outputs",
        "analysis",
        "__pycache__",
    }

    result = []

    pattern = re.compile(
        re.escape(symbol)
    )

    for path in repo.rglob("*.py"):

        try:
            rel = path.relative_to(repo)
        except ValueError:
            continue

        if any(
            part in excluded
            for part in rel.parts
        ):
            continue

        lines = read_lines(path)

        for line_number, line in enumerate(
            lines,
            start=1,
        ):

            if pattern.search(line):

                result.append({
                    "file":
                        str(rel),

                    "line":
                        line_number,

                    "source":
                        line.strip(),
                })

    return result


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

    for rel in TARGETS:

        path = (
            repo / rel
        ).resolve()

        if not path.is_file():
            continue

        files.append({
            "relative_path":
                rel,

            "path":
                str(path),

            "sha256":
                sha256(path),

            "definitions":
                get_definitions(path),

            "search_contexts":
                search_contexts(path),
        })

    symbols = [
        "run_simulation",
        "simulate_at_each_physics_step",
        "process_actions",
        "apply_actions",
        "apply_torques_at_dof",
        "policy_act",
        "rl_inference",
        "InferenceSession",
        "eval_agent",
    ]

    call_sites = {
        symbol:
            repo_call_sites(
                repo,
                symbol,
            )
        for symbol in symbols
    }

    json_path = (
        out
        / "policy_execution_path.json"
    )

    evidence_path = (
        out
        / "policy_execution_path_source.txt"
    )

    report_path = (
        out
        / "policy_execution_path_summary.md"
    )

    json_path.write_text(
        json.dumps(
            {
                "repo":
                    str(repo),

                "files":
                    files,

                "call_sites":
                    call_sites,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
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
                f"FILE="
                f"{record['relative_path']}\n"
            )

            f.write(
                f"SHA256="
                f"{record['sha256']}\n"
            )

            f.write(
                "=" * 100
                + "\n\n"
            )

            for definition in record[
                "definitions"
            ]:

                f.write(
                    "#" * 80
                    + "\n"
                )

                f.write(
                    f"FUNCTION="
                    f"{definition['name']}\n"
                )

                f.write(
                    f"LINES="
                    f"{definition['start']}-"
                    f"{definition['end']}\n"
                )

                f.write(
                    "#" * 80
                    + "\n"
                )

                f.write(
                    definition[
                        "source"
                    ]
                    + "\n\n"
                )

            f.write(
                "\nSEARCH CONTEXTS\n\n"
            )

            for item in record[
                "search_contexts"
            ]:

                f.write(
                    "-" * 80
                    + "\n"
                )

                f.write(
                    f"line="
                    f"{item['line']} "
                    f"terms="
                    f"{','.join(item['terms'])}\n"
                )

                f.write(
                    item["context"]
                    + "\n"
                )

        f.write(
            "\n"
            + "=" * 100
            + "\nCALL SITES\n"
            + "=" * 100
            + "\n"
        )

        for symbol, rows in call_sites.items():

            f.write(
                f"\n## {symbol}\n"
            )

            for row in rows:

                f.write(
                    f"{row['file']}:"
                    f"{row['line']} | "
                    f"{row['source']}\n"
                )

    with report_path.open(
        "w",
        encoding="utf-8",
    ) as f:

        f.write(
            "# Policy to Classic MuJoCo execution-path audit\n\n"
        )

        f.write(
            "Static source inspection only; "
            "no policy or simulator was executed.\n\n"
        )

        f.write(
            "## Target files\n\n"
        )

        for record in files:

            f.write(
                f"- `{record['relative_path']}` "
                f"`{record['sha256']}`\n"
            )

        f.write(
            "\n## Symbol call-site counts\n\n"
        )

        f.write(
            "| Symbol | Call/search sites |\n"
        )

        f.write(
            "|---|---:|\n"
        )

        for symbol, rows in call_sites.items():

            f.write(
                f"| `{symbol}` "
                f"| {len(rows)} |\n"
            )

    # --------------------------------------------------------
    # Terminal output
    # --------------------------------------------------------

    print(
        "===== RUN_SIM EXECUTION ====="
    )

    for record in files:

        if record[
            "relative_path"
        ].endswith(
            "run_sim.py"
        ):

            for definition in record[
                "definitions"
            ]:

                if (
                    definition[
                        "name"
                    ].endswith(
                        "run_simulation"
                    )
                    or definition[
                        "name"
                    ].endswith(
                        "main"
                    )
                ):

                    print()
                    print(
                        f"FILE="
                        f"{record['relative_path']}"
                    )

                    print(
                        definition[
                            "source"
                        ]
                    )

    print()
    print(
        "===== EVALUATION / POLICY LOAD PATH ====="
    )

    preferred = (
        "eval_agent.py",
        "inference_helpers.py",
        "fast_sac_agent.py",
        "policies/base.py",
    )

    for record in files:

        if not any(
            token
            in record[
                "relative_path"
            ]
            for token in preferred
        ):
            continue

        for definition in record[
            "definitions"
        ]:

            name = (
                definition[
                    "name"
                ].lower()
            )

            if any(
                token in name
                for token in (
                    "eval",
                    "policy",
                    "inference",
                    "model",
                    "checkpoint",
                )
            ):

                print()
                print(
                    f"FILE="
                    f"{record['relative_path']}"
                )

                print(
                    f"FUNCTION="
                    f"{definition['name']}"
                )

                print(
                    definition[
                        "source"
                    ]
                )

    print()
    print(
        "===== ENVIRONMENT STEP / ACTION FLOW ====="
    )

    preferred = (
        "base_task.py",
        "locomotion_manager.py",
        "action/manager.py",
        "joint_control.py",
        "mujoco.py",
        "classic_backend.py",
    )

    shown = 0

    for record in files:

        if not any(
            token
            in record[
                "relative_path"
            ]
            for token in preferred
        ):
            continue

        for definition in record[
            "definitions"
        ]:

            name = (
                definition[
                    "name"
                ].lower()
            )

            if any(
                token in name
                for token in (
                    "step",
                    "action",
                    "torque",
                    "simulate",
                )
            ):

                print()
                print(
                    f"FILE="
                    f"{record['relative_path']}"
                )

                print(
                    f"FUNCTION="
                    f"{definition['name']}"
                )

                print(
                    definition[
                        "source"
                    ]
                )

                shown += 1

                if shown >= 20:
                    break

        if shown >= 20:
            break

    print()
    print(
        "===== CRITICAL CALL SITES ====="
    )

    for symbol in symbols:

        print()
        print(
            f"--- {symbol} ---"
        )

        rows = call_sites[
            symbol
        ]

        if not rows:
            print("NONE")
            continue

        for row in rows[:30]:

            print(
                f"{row['file']}:"
                f"{row['line']} | "
                f"{row['source']}"
            )

    print()
    print(
        "===== OUTPUTS ====="
    )

    print(
        f"summary={report_path}"
    )

    print(
        f"source={evidence_path}"
    )

    print(
        f"json={json_path}"
    )

    print()
    print(
        "POLICY_EXECUTION_PATH_AUDIT=PASS"
    )


if __name__ == "__main__":
    main()
