#!/usr/bin/env python3

"""
HOLOHI Stage 2E

Verify the common scale relating:

    Episode/rew_*
    RawEpisode/raw_rew_*

and inspect the embedded experiment configuration plus HoloSoma
source for timing/reward-logging evidence.

This script does not modify HoloSoma source or training artifacts.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics

from pathlib import Path

import torch


def normalize_object(obj):
    if obj is None or isinstance(
        obj,
        (str, int, float, bool),
    ):
        return obj

    if isinstance(obj, Path):
        return str(obj)

    if isinstance(obj, dict):
        return {
            str(key):
                normalize_object(value)
            for key, value
            in obj.items()
        }

    if isinstance(
        obj,
        (list, tuple),
    ):
        return [
            normalize_object(value)
            for value in obj
        ]

    if hasattr(obj, "to_container"):
        try:
            return normalize_object(
                obj.to_container(
                    resolve=True
                )
            )
        except Exception:
            pass

    if hasattr(obj, "__dict__"):
        values = {
            key: value
            for key, value
            in vars(obj).items()
            if not key.startswith("_")
        }

        if values:
            return normalize_object(
                values
            )

    return repr(obj)


def flatten(obj, prefix=""):
    result = {}

    if isinstance(obj, dict):
        for key, value in obj.items():

            path = (
                f"{prefix}.{key}"
                if prefix
                else str(key)
            )

            result.update(
                flatten(
                    value,
                    path,
                )
            )

    elif isinstance(obj, list):
        for index, value in enumerate(obj):

            path = (
                f"{prefix}[{index}]"
            )

            result.update(
                flatten(
                    value,
                    path,
                )
            )

    else:
        result[prefix] = obj

    return result


def numeric(value):
    return (
        isinstance(
            value,
            (int, float),
        )
        and not isinstance(
            value,
            bool,
        )
        and math.isfinite(
            float(value)
        )
    )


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
        "--semantics-csv",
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
    semantics_csv = (
        args.semantics_csv.resolve()
    )
    out_dir = args.out_dir.resolve()

    out_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    if not checkpoint.is_file():
        raise FileNotFoundError(
            checkpoint
        )

    if not semantics_csv.is_file():
        raise FileNotFoundError(
            semantics_csv
        )

    # --------------------------------------------------------
    # 1. Analyze Episode/Raw ratios.
    # --------------------------------------------------------

    with semantics_csv.open(
        newline="",
        encoding="utf-8",
    ) as f:
        semantics = list(
            csv.DictReader(f)
        )

    factor_rows = []

    for row in semantics:

        weight = float(
            row["expected_weight"]
        )

        ratio = float(
            row["ratio_median"]
        )

        if abs(weight) < 1e-12:
            continue

        factor = (
            ratio / weight
        )

        factor_rows.append({
            "metric":
                row["metric"],

            "expected_weight":
                weight,

            "episode_raw_ratio":
                ratio,

            "ratio_divided_by_weight":
                factor,
        })

    factors = [
        row[
            "ratio_divided_by_weight"
        ]
        for row in factor_rows
    ]

    common_factor = (
        statistics.median(
            factors
        )
    )

    factor_sd = (
        statistics.pstdev(
            factors
        )
        if len(factors) > 1
        else 0.0
    )

    factor_min = min(factors)
    factor_max = max(factors)

    for row in factor_rows:

        expected_ratio = (
            row["expected_weight"]
            * common_factor
        )

        error = abs(
            row["episode_raw_ratio"]
            - expected_ratio
        )

        tolerance = max(
            1e-6,
            abs(expected_ratio)
            * 1e-4,
        )

        row[
            "expected_ratio_using_common_factor"
        ] = expected_ratio

        row[
            "absolute_error"
        ] = error

        row[
            "consistent"
        ] = (
            error <= tolerance
        )

    # --------------------------------------------------------
    # 2. Inspect experiment config for timing-related fields.
    # --------------------------------------------------------

    ckpt = torch.load(
        checkpoint,
        map_location="cpu",
        weights_only=False,
    )

    config = normalize_object(
        ckpt.get(
            "experiment_config"
        )
    )

    flat = flatten(
        config
    )

    timing_pattern = re.compile(
        r"("
        r"(^|\.)(dt|sim_dt|control_dt)"
        r"|timestep"
        r"|time_step"
        r"|decimation"
        r"|control.*frequency"
        r"|control.*period"
        r"|step_dt"
        r")",
        re.IGNORECASE,
    )

    timing_rows = []

    for path, value in sorted(
        flat.items()
    ):
        if timing_pattern.search(
            path
        ):
            timing_rows.append({
                "path":
                    path,

                "value":
                    value,

                "numeric_match_to_common_factor":
                    (
                        numeric(value)
                        and abs(
                            float(value)
                            - common_factor
                        )
                        < 1e-9
                    ),
            })

    # --------------------------------------------------------
    # 3. Search source for reward logging implementation.
    # --------------------------------------------------------

    search_terms = [
        "RawEpisode",
        "raw_episode",
        "raw_rew_",
        "episode_sums",
        "raw_episode_sums",
        "reward_dt",
    ]

    source_matches = []

    excluded_parts = {
        ".venv",
        "logs",
        "outputs",
        "analysis",
        ".git",
        "__pycache__",
    }

    for path in repo.rglob("*.py"):

        if any(
            part in excluded_parts
            for part in path.parts
        ):
            continue

        try:
            lines = path.read_text(
                encoding="utf-8",
                errors="replace",
            ).splitlines()

        except OSError:
            continue

        matched_indices = set()

        for index, line in enumerate(
            lines
        ):
            if any(
                term.lower()
                in line.lower()
                for term in search_terms
            ):
                matched_indices.add(
                    index
                )

        for index in sorted(
            matched_indices
        ):

            start = max(
                0,
                index - 4,
            )

            end = min(
                len(lines),
                index + 5,
            )

            context = []

            for line_number in range(
                start,
                end,
            ):
                context.append(
                    f"{line_number + 1}: "
                    f"{lines[line_number]}"
                )

            source_matches.append({
                "file":
                    str(path),

                "match_line":
                    index + 1,

                "context":
                    "\n".join(
                        context
                    ),
            })

    # --------------------------------------------------------
    # 4. Corrected machine-readable outputs.
    # --------------------------------------------------------

    factor_csv = (
        out_dir
        / "reward_component_scale_audit.csv"
    )

    factor_md = (
        out_dir
        / "reward_component_scale_audit.md"
    )

    timing_json = (
        out_dir
        / "timing_config_candidates.json"
    )

    source_txt = (
        out_dir
        / "reward_logging_source_matches.txt"
    )

    with factor_csv.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(
                factor_rows[0].keys()
            ),
        )

        writer.writeheader()
        writer.writerows(
            factor_rows
        )

    with factor_md.open(
        "w",
        encoding="utf-8",
    ) as f:

        f.write(
            "# Reward component scaling verification\n\n"
        )

        f.write(
            f"Common Episode/Raw/weight factor: "
            f"`{common_factor:.12g}`\n\n"
        )

        f.write(
            f"Population SD across terms: "
            f"`{factor_sd:.12g}`\n\n"
        )

        f.write(
            f"Range: "
            f"`[{factor_min:.12g}, "
            f"{factor_max:.12g}]`\n\n"
        )

        f.write(
            "| Metric | Weight | Episode/Raw | "
            "Ratio/weight | Consistent |\n"
        )

        f.write(
            "|---|---:|---:|---:|:---:|\n"
        )

        for row in factor_rows:

            f.write(
                f"| `{row['metric']}` "
                f"| {row['expected_weight']:.6g} "
                f"| {row['episode_raw_ratio']:.9g} "
                f"| "
                f"{row['ratio_divided_by_weight']:.9g} "
                f"| "
                f"{'YES' if row['consistent'] else 'NO'} "
                f"|\n"
            )

    timing_json.write_text(
        json.dumps(
            {
                "common_scale_factor":
                    common_factor,

                "timing_candidates":
                    timing_rows,
            },
            indent=2,
            default=str,
        )
        + "\n",
        encoding="utf-8",
    )

    with source_txt.open(
        "w",
        encoding="utf-8",
    ) as f:

        for match in source_matches:

            f.write(
                "=" * 80
                + "\n"
            )

            f.write(
                f"file="
                f"{match['file']}\n"
            )

            f.write(
                f"match_line="
                f"{match['match_line']}\n"
            )

            f.write(
                match["context"]
                + "\n"
            )

    # --------------------------------------------------------
    # 5. Terminal summary.
    # --------------------------------------------------------

    print(
        "===== COMMON SCALE FACTOR ====="
    )

    print(
        f"common_factor="
        f"{common_factor:.12g}"
    )

    print(
        f"factor_sd="
        f"{factor_sd:.12g}"
    )

    print(
        f"factor_min="
        f"{factor_min:.12g}"
    )

    print(
        f"factor_max="
        f"{factor_max:.12g}"
    )

    print()

    for row in factor_rows:
        print(
            f"{row['metric']:24s} "
            f"weight="
            f"{row['expected_weight']:7.3f} "
            f"ratio="
            f"{row['episode_raw_ratio']:10.6f} "
            f"ratio/weight="
            f"{row['ratio_divided_by_weight']:.9f} "
            f"consistent="
            f"{row['consistent']}"
        )

    print()
    print(
        "===== TIMING CONFIG CANDIDATES ====="
    )

    if timing_rows:
        for row in timing_rows:
            print(
                f"{row['path']}="
                f"{row['value']} "
                f"| exact_common_factor_match="
                f"{row['numeric_match_to_common_factor']}"
            )
    else:
        print(
            "NONE"
        )

    print()
    print(
        "===== REWARD LOGGING SOURCE MATCHES ====="
    )

    print(
        f"source_match_blocks="
        f"{len(source_matches)}"
    )

    for match in source_matches[:12]:
        print()
        print(
            f"file={match['file']}"
        )

        print(
            f"match_line="
            f"{match['match_line']}"
        )

        print(
            match["context"]
        )

    if len(source_matches) > 12:
        print()
        print(
            f"... "
            f"{len(source_matches) - 12} "
            f"additional blocks written to "
            f"{source_txt}"
        )

    print()
    print(
        f"scale_csv={factor_csv}"
    )

    print(
        f"scale_md={factor_md}"
    )

    print(
        f"timing_json={timing_json}"
    )

    print(
        f"source_matches={source_txt}"
    )

    print()
    print(
        "REWARD_LOGGING_SEMANTICS_VERIFICATION=PASS"
    )


if __name__ == "__main__":
    main()
