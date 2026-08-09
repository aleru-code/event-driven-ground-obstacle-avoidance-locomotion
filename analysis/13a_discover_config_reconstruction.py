#!/usr/bin/env python3

from __future__ import annotations

import argparse
import importlib
import inspect
import json
import re
from pathlib import Path

import torch


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--repo",
        required=True,
        type=Path,
    )

    parser.add_argument(
        "--checkpoint",
        required=True,
        type=Path,
    )

    parser.add_argument(
        "--run-dir",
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
    checkpoint = args.checkpoint.resolve()
    run_dir = args.run_dir.resolve()
    out = args.out_dir.resolve()

    out.mkdir(
        parents=True,
        exist_ok=True,
    )

    print(
        "===== CHECKPOINT CONFIG TYPE ====="
    )

    state = torch.load(
        checkpoint,
        map_location="cpu",
        weights_only=False,
    )

    print(
        "checkpoint_keys="
        + ",".join(
            sorted(
                str(k)
                for k in state.keys()
            )
        )
    )

    config = state.get(
        "experiment_config"
    )

    print(
        f"experiment_config_type="
        f"{type(config)}"
    )

    if isinstance(config, dict):

        print(
            "experiment_config_top_keys="
            + ",".join(
                sorted(
                    str(k)
                    for k in config.keys()
                )
            )
        )

    print()
    print(
        "===== SAVED CONFIG FILES IN RUN DIRECTORY ====="
    )

    config_candidates = []

    patterns = [
        "*.yaml",
        "*.yml",
        "*.json",
        "*.toml",
    ]

    for pattern in patterns:

        for path in sorted(
            run_dir.glob(pattern)
        ):

            config_candidates.append(
                path
            )

            print(
                f"{path.name} "
                f"| size={path.stat().st_size}"
            )

    if not config_candidates:
        print("NONE")

    print()
    print(
        "===== EXPERIMENTCONFIG DEFINITIONS ====="
    )

    class_matches = []

    excluded = {
        ".git",
        ".venv",
        "logs",
        "outputs",
        "analysis",
        "__pycache__",
    }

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

        text = path.read_text(
            encoding="utf-8",
            errors="replace",
        )

        if re.search(
            r"class\s+ExperimentConfig\b",
            text,
        ):
            class_matches.append(
                path
            )

            print(
                f"file={rel}"
            )

            lines = text.splitlines()

            for i, line in enumerate(
                lines,
                start=1,
            ):

                if (
                    "class ExperimentConfig"
                    in line
                    or "from_dict"
                    in line
                    or "load_config"
                    in line
                    or "load("
                    in line
                    or "from_yaml"
                    in line
                    or "from_json"
                    in line
                ):
                    start = max(
                        1,
                        i - 3,
                    )

                    end = min(
                        len(lines),
                        i + 8,
                    )

                    print(
                        f"--- context {start}-{end} ---"
                    )

                    for n in range(
                        start,
                        end + 1,
                    ):
                        print(
                            f"{n}: "
                            f"{lines[n - 1]}"
                        )

    print()
    print(
        "===== EVAL_AGENT CONFIG LOAD CONTEXT ====="
    )

    eval_path = (
        repo
        / "src/holosoma/holosoma/eval_agent.py"
    )

    text = eval_path.read_text(
        encoding="utf-8",
        errors="replace",
    )

    lines = text.splitlines()

    needles = [
        "ExperimentConfig",
        "load_checkpoint",
        "saved_config",
        "checkpoint_cfg",
        "load_config",
        "from_dict",
        "from_yaml",
        "parse",
        "config",
    ]

    hit_lines = set()

    for i, line in enumerate(lines):

        lower = line.lower()

        if any(
            needle.lower()
            in lower
            for needle in needles
        ):
            hit_lines.add(i)

    # Merge nearby hits into blocks.
    blocks = []

    for i in sorted(hit_lines):

        start = max(
            0,
            i - 5,
        )

        end = min(
            len(lines),
            i + 8,
        )

        if (
            blocks
            and start
            <= blocks[-1][1]
        ):
            blocks[-1] = (
                blocks[-1][0],
                max(
                    blocks[-1][1],
                    end,
                ),
            )
        else:
            blocks.append(
                (start, end)
            )

    for start, end in blocks:

        print(
            f"--- eval_agent.py "
            f"{start + 1}-{end} ---"
        )

        for i in range(
            start,
            end,
        ):
            print(
                f"{i + 1}: "
                f"{lines[i]}"
            )

    print()
    print(
        "===== CONFIG-RELATED FUNCTIONS ACROSS REPO ====="
    )

    function_pattern = re.compile(
        r"^\s*(?:async\s+)?def\s+"
        r"([A-Za-z0-9_]*"
        r"(?:config|checkpoint)"
        r"[A-Za-z0-9_]*)\s*\(",
        re.IGNORECASE,
    )

    matches = []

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

        for line_no, line in enumerate(
            path.read_text(
                encoding="utf-8",
                errors="replace",
            ).splitlines(),
            start=1,
        ):

            m = function_pattern.match(
                line
            )

            if m:
                matches.append({
                    "file":
                        str(rel),

                    "line":
                        line_no,

                    "function":
                        m.group(1),

                    "source":
                        line.strip(),
                })

    for row in matches:

        print(
            f"{row['file']}:"
            f"{row['line']} | "
            f"{row['source']}"
        )

    payload = {
        "checkpoint":
            str(checkpoint),

        "experiment_config_type":
            str(type(config)),

        "experiment_config_top_keys":
            (
                sorted(
                    str(k)
                    for k in config.keys()
                )
                if isinstance(
                    config,
                    dict,
                )
                else None
            ),

        "saved_config_files":
            [
                str(path)
                for path
                in config_candidates
            ],

        "experiment_config_class_files":
            [
                str(path)
                for path
                in class_matches
            ],

        "config_related_functions":
            matches,
    }

    output_json = (
        out
        / "config_reconstruction_discovery.json"
    )

    output_json.write_text(
        json.dumps(
            payload,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    print()
    print(
        f"output={output_json}"
    )

    print(
        "CONFIG_RECONSTRUCTION_DISCOVERY=PASS"
    )


if __name__ == "__main__":
    main()
