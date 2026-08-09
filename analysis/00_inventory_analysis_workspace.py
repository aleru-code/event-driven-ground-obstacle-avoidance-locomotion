#!/usr/bin/env python3
"""
HOLOHI Stage 0: read-only analysis-workspace inventory.

Scans an analysis directory recursively, hashes evidence files, and identifies
likely final checkpoints, ONNX exports, console logs, and prior derived datasets.

It does not load checkpoints and does not modify any input file.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from typing import Iterable

HASH_SUFFIXES = {".pt", ".onnx", ".log", ".txt", ".csv", ".tsv", ".json", ".md", ".py", ".yaml", ".yml", ".toml"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def classify(path: Path) -> str:
    s = str(path).lower()
    if "original" in s and "tuned" not in s:
        return "original"
    if "tuned" in s or "policy-tuning" in s or "resume30" in s or "resume50" in s:
        return "tuned"
    return "unclassified"


def role(path: Path) -> str:
    name = path.name.lower()
    suffix = path.suffix.lower()

    if name == "model_0080000.pt":
        return "final_80k_pt"
    if name == "model_0080000.onnx":
        return "final_80k_onnx"
    if suffix == ".pt" and name.startswith("model_"):
        return "checkpoint_pt"
    if suffix == ".onnx" and name.startswith("model_"):
        return "checkpoint_onnx"
    if suffix in {".log", ".txt"} and ("console" in name or "train" in name):
        return "training_log"
    if "training_timeseries" in name and suffix == ".csv":
        return "training_timeseries"
    if "checkpoint_summary" in name and suffix in {".csv", ".tsv", ".md"}:
        return "checkpoint_summary"
    if "artifact_manifest" in name and suffix == ".csv":
        return "artifact_manifest"
    if "provenance" in name and suffix == ".json":
        return "provenance"
    if suffix == ".py":
        return "analysis_script"
    if suffix == ".md":
        return "documentation"
    return "other_evidence"


def iter_files(root: Path) -> Iterable[Path]:
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.suffix.lower() in HASH_SUFFIXES:
            yield p


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--analysis-dir",
        type=Path,
        default=Path("/home/aleru/Projects/holosoma/analysis"),
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Defaults to ANALYSIS_DIR/_audit",
    )
    args = ap.parse_args()

    root = args.analysis_dir.expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"analysis directory not found: {root}")

    out = (args.out_dir or (root / "_audit")).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    for path in iter_files(root):
        # Do not inventory files produced by this script itself.
        try:
            path.relative_to(out)
            if path.parent == out:
                continue
        except ValueError:
            pass

        st = path.stat()
        rows.append(
            {
                "relative_path": str(path.relative_to(root)),
                "absolute_path": str(path),
                "classification": classify(path),
                "role": role(path),
                "suffix": path.suffix.lower(),
                "size_bytes": st.st_size,
                "mtime_ns": st.st_mtime_ns,
                "sha256": sha256(path),
            }
        )

    manifest_csv = out / "workspace_manifest.csv"
    manifest_json = out / "workspace_manifest.json"
    summary_txt = out / "workspace_summary.txt"

    fields = ["relative_path", "absolute_path", "classification", "role", "suffix", "size_bytes", "mtime_ns", "sha256"]
    with manifest_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    manifest_json.write_text(
        json.dumps(
            {
                "analysis_dir": str(root),
                "file_count": len(rows),
                "files": rows,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    counts = {}
    for r in rows:
        key = (r["classification"], r["role"])
        counts[key] = counts.get(key, 0) + 1

    finalists = [r for r in rows if r["role"] in {"final_80k_pt", "final_80k_onnx"}]
    logs = [r for r in rows if r["role"] == "training_log"]
    summaries = [
        r for r in rows if r["role"] in {"training_timeseries", "checkpoint_summary", "artifact_manifest", "provenance"}
    ]

    lines = [
        "===== HOLOHI ANALYSIS WORKSPACE INVENTORY =====",
        f"analysis_dir={root}",
        f"evidence_files={len(rows)}",
        "",
        "===== COUNTS =====",
    ]
    for (cls, r), n in sorted(counts.items()):
        lines.append(f"{cls:12s} | {r:24s} | {n}")

    lines += ["", "===== FINAL 80K CANDIDATES ====="]
    if finalists:
        for r in finalists:
            lines += [
                f"class={r['classification']}",
                f"role={r['role']}",
                f"path={r['absolute_path']}",
                f"sha256={r['sha256']}",
                "",
            ]
    else:
        lines.append("NONE")

    lines += ["", "===== TRAINING LOG CANDIDATES ====="]
    if logs:
        for r in logs:
            lines.append(f"class={r['classification']} | size={r['size_bytes']} | {r['absolute_path']}")
    else:
        lines.append("NONE")

    lines += ["", "===== EXISTING DERIVED DATA ====="]
    if summaries:
        for r in summaries:
            lines.append(f"class={r['classification']} | role={r['role']} | {r['absolute_path']}")
    else:
        lines.append("NONE")

    lines += [
        "",
        f"manifest_csv={manifest_csv}",
        f"manifest_json={manifest_json}",
        "WORKSPACE_INVENTORY=PASS",
    ]

    summary_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
