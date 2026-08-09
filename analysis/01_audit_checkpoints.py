#!/usr/bin/env python3
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def normalize(obj):
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): normalize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [normalize(v) for v in obj]
    if hasattr(obj, "to_container"):
        try:
            return normalize(obj.to_container(resolve=True))
        except Exception:
            pass
    if hasattr(obj, "__dict__"):
        d = {k: v for k, v in vars(obj).items() if not k.startswith("_")}
        if d:
            return normalize(d)
    return repr(obj)

def flatten(obj, prefix=""):
    out = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            key = f"{prefix}.{k}" if prefix else str(k)
            out.update(flatten(v, key))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            key = f"{prefix}[{i}]"
            out.update(flatten(v, key))
    else:
        out[prefix] = obj
    return out

def value_equal(a, b):
    if isinstance(a, float) and isinstance(b, float):
        if math.isnan(a) and math.isnan(b):
            return True
    return a == b

def load_checkpoint(path: Path):
    import torch
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict):
        raise TypeError(f"{path}: expected dict checkpoint, got {type(ckpt)!r}")
    return ckpt

def validate_onnx(path: Path):
    import onnx
    import onnxruntime as ort
    model = onnx.load(str(path))
    onnx.checker.check_model(model)
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    inputs = [{"name": i.name, "shape": i.shape, "type": i.type} for i in sess.get_inputs()]
    outputs = [{"name": o.name, "shape": o.shape, "type": o.type} for o in sess.get_outputs()]
    return {"inputs": inputs, "outputs": outputs, "providers": sess.get_providers()}

def checkpoint_record(label, pt, onnx):
    ckpt = load_checkpoint(pt)
    if ckpt.get("global_step") != 80000:
        raise AssertionError(f"{label}: global_step={ckpt.get('global_step')} != 80000")
    if ckpt.get("iteration") != 80000:
        raise AssertionError(f"{label}: iteration={ckpt.get('iteration')} != 80000")
    config = normalize(ckpt.get("experiment_config"))
    state_keys = sorted(k for k in ckpt if "state" in k.lower() or "optim" in k.lower())
    return {
        "label": label,
        "pt_path": str(pt),
        "pt_size_bytes": pt.stat().st_size,
        "pt_sha256": sha256(pt),
        "onnx_path": str(onnx),
        "onnx_size_bytes": onnx.stat().st_size,
        "onnx_sha256": sha256(onnx),
        "global_step": ckpt.get("global_step"),
        "iteration": ckpt.get("iteration"),
        "checkpoint_keys": sorted(map(str, ckpt.keys())),
        "state_related_keys": state_keys,
        "experiment_config": config,
        "onnx": validate_onnx(onnx),
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--original-pt", required=True, type=Path)
    ap.add_argument("--original-onnx", required=True, type=Path)
    ap.add_argument("--tuned-pt", required=True, type=Path)
    ap.add_argument("--tuned-onnx", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    for p in [args.original_pt, args.original_onnx, args.tuned_pt, args.tuned_onnx]:
        if not p.is_file():
            raise FileNotFoundError(p)

    original = checkpoint_record("original_80k", args.original_pt, args.original_onnx)
    tuned = checkpoint_record("tuned_80k", args.tuned_pt, args.tuned_onnx)

    fo = flatten(original["experiment_config"])
    ft = flatten(tuned["experiment_config"])
    all_keys = sorted(set(fo) | set(ft))
    diff = []
    for key in all_keys:
        a = fo.get(key, "<MISSING>")
        b = ft.get(key, "<MISSING>")
        diff.append({
            "parameter": key,
            "original": a,
            "tuned": b,
            "same": value_equal(a, b),
        })

    out_json = args.out_dir / "original_vs_tuned_config_diff.json"
    out_md = args.out_dir / "original_vs_tuned_config_diff.md"
    manifest = args.out_dir / "artifact_manifest_original_vs_tuned.csv"

    payload = {"original": original, "tuned": tuned, "config_diff": diff}
    out_json.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")

    with out_md.open("w", encoding="utf-8") as f:
        f.write("# Original vs tuned checkpoint/config audit\n\n")
        f.write(f"- Original PT SHA256: `{original['pt_sha256']}`\n")
        f.write(f"- Tuned PT SHA256: `{tuned['pt_sha256']}`\n")
        f.write(f"- Original ONNX SHA256: `{original['onnx_sha256']}`\n")
        f.write(f"- Tuned ONNX SHA256: `{tuned['onnx_sha256']}`\n\n")
        f.write("| Parameter | Original | Tuned | Same |\n|---|---|---|:---:|\n")
        for r in diff:
            if not r["same"]:
                a = str(r["original"]).replace("|", "\\|")
                b = str(r["tuned"]).replace("|", "\\|")
                f.write(f"| `{r['parameter']}` | `{a}` | `{b}` | NO |\n")

    with manifest.open("w", newline="", encoding="utf-8") as f:
        fields = ["label", "artifact_type", "path", "size_bytes", "sha256", "global_step", "iteration"]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for rec in (original, tuned):
            for kind in ("pt", "onnx"):
                w.writerow({
                    "label": rec["label"],
                    "artifact_type": kind,
                    "path": rec[f"{kind}_path"],
                    "size_bytes": rec[f"{kind}_size_bytes"],
                    "sha256": rec[f"{kind}_sha256"],
                    "global_step": rec["global_step"],
                    "iteration": rec["iteration"],
                })

    changed = [r for r in diff if not r["same"]]
    print(f"config_fields={len(diff)}")
    print(f"changed_fields={len(changed)}")
    print(f"json={out_json}")
    print(f"markdown={out_md}")
    print(f"manifest={manifest}")
    print("CHECKPOINT_CONFIG_AUDIT=PASS")

if __name__ == "__main__":
    main()
