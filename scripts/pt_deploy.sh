#!/usr/bin/env bash
# HOLOHI deployment wrapper for one or two local PT/ONNX locomotion policies.
set -Eeuo pipefail

STEP="PT_DEPLOY"
CHECK_ONLY=0

fail() {
  local message="${1:-Unknown failure}"
  echo
  echo "$STEP | FAIL | $message"
  exit 1
}

usage() {
  cat <<'EOF'
Usage:
  ./scripts/pt_deploy.sh [--check] /path/to/primary.pt
  ./scripts/pt_deploy.sh [--check] /path/to/primary.onnx
  ./scripts/pt_deploy.sh [--check] /path/to/primary.pt /path/to/secondary.pt
  ./scripts/pt_deploy.sh [--check] /path/to/primary.onnx /path/to/secondary.onnx

Each PT input requires a matching sibling ONNX with the same basename.
run_policy.py deploys the ONNX artifacts.

With one input, the HoloSoma preset supplies its bundled safety policy as
the secondary. With two inputs, the second input replaces that secondary.
Press x during keyboard control to switch primary/secondary policies.

Environment:
  HOLOSOMA_RUNTIME_LOG_DIR
      Optional directory for runtime logs.
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi

if [[ "${1:-}" == "--check" ]]; then
  CHECK_ONLY=1
  shift
fi

[[ $# -ge 1 && $# -le 2 ]] || {
  usage
  fail "One primary model and, optionally, one secondary model are required"
}

SCRIPT_DIR="$(
  cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &&
    pwd
)"

REPO_ROOT="$(
  cd -- "$SCRIPT_DIR/.." &&
    pwd
)"

SETUP="$REPO_ROOT/scripts/source_inference_setup.sh"
ENTRY="$REPO_ROOT/src/holosoma_inference/holosoma_inference/run_policy.py"
SOURCE_ROOT="$REPO_ROOT/src/holosoma_inference"
LOG_DIR="${HOLOSOMA_RUNTIME_LOG_DIR:-$REPO_ROOT/logs/runtime}"

[[ -f "$SETUP" ]] ||
  fail "Missing inference activation script: $SETUP"

[[ -f "$ENTRY" ]] ||
  fail "Missing policy entry point: $ENTRY"

resolve_model() {
  local role="$1"
  local input="$2"
  local extension
  local pt_model=""
  local onnx_model

  [[ -e "$input" ]] ||
    fail "$role model does not exist: $input"

  input="$(readlink -f -- "$input")"
  extension="${input##*.}"

  case "$extension" in
  pt)
    pt_model="$input"
    onnx_model="${input%.pt}.onnx"

    [[ -f "$onnx_model" ]] ||
      fail "$role matching sibling ONNX missing: $onnx_model"
    ;;

  onnx)
    onnx_model="$input"
    ;;

  *)
    fail "$role model has unsupported extension: .$extension"
    ;;
  esac

  [[ -s "$onnx_model" ]] ||
    fail "$role ONNX model is missing or empty: $onnx_model"

  printf -v "${role}_PT_MODEL" '%s' "$pt_model"
  printf -v "${role}_ONNX_MODEL" '%s' "$onnx_model"
}

resolve_model PRIMARY "$1"

CUSTOM_SECONDARY=0
SECONDARY_PT_MODEL=""
SECONDARY_ONNX_MODEL=""

if [[ $# -eq 2 ]]; then
  CUSTOM_SECONDARY=1
  resolve_model SECONDARY "$2"
fi

if pgrep -af '[r]un_policy\.py.*inference:g1-29dof-loco' \
  >/dev/null; then
  pgrep -af \
    '[r]un_policy\.py.*inference:g1-29dof-loco' || true

  fail "A G1 locomotion policy process is already active"
fi

echo "$STEP | START"
echo "repository=$REPO_ROOT"

echo
echo "===== RESOLVED ARTIFACTS ====="

if [[ -n "$PRIMARY_PT_MODEL" ]]; then
  echo "primary_pt_model=$PRIMARY_PT_MODEL"
  echo "primary_pt_size_bytes=$(stat -c '%s' "$PRIMARY_PT_MODEL")"
  echo "primary_pt_sha256=$(sha256sum "$PRIMARY_PT_MODEL" | cut -d' ' -f1)"
fi

echo "primary_onnx_model=$PRIMARY_ONNX_MODEL"
echo "primary_onnx_size_bytes=$(stat -c '%s' "$PRIMARY_ONNX_MODEL")"
echo "primary_onnx_sha256=$(sha256sum "$PRIMARY_ONNX_MODEL" | cut -d' ' -f1)"

if [[ "$CUSTOM_SECONDARY" -eq 1 ]]; then
  if [[ -n "$SECONDARY_PT_MODEL" ]]; then
    echo "secondary_pt_model=$SECONDARY_PT_MODEL"
    echo "secondary_pt_size_bytes=$(stat -c '%s' "$SECONDARY_PT_MODEL")"
    echo "secondary_pt_sha256=$(sha256sum "$SECONDARY_PT_MODEL" | cut -d' ' -f1)"
  fi

  echo "secondary_onnx_model=$SECONDARY_ONNX_MODEL"
  echo "secondary_onnx_size_bytes=$(stat -c '%s' "$SECONDARY_ONNX_MODEL")"
  echo "secondary_onnx_sha256=$(sha256sum "$SECONDARY_ONNX_MODEL" | cut -d' ' -f1)"
else
  echo "secondary_onnx_model=HoloSoma bundled safety policy (preset default)"
fi

export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$SOURCE_ROOT${PYTHONPATH:+:$PYTHONPATH}"

source "$SETUP"

REPO_ROOT="$REPO_ROOT" \
  python <<'PY'
import os
from pathlib import Path

import holosoma_inference
import onnxruntime

repo = Path(os.environ["REPO_ROOT"]).resolve()
source = Path(holosoma_inference.__file__).resolve()

print(f"holosoma_inference_file={source}")
print(f"source_is_repository={source.is_relative_to(repo)}")
print(f"onnxruntime_version={onnxruntime.__version__}")

if not source.is_relative_to(repo):
    raise SystemExit(
        "Holosoma inference did not load from the wrapper repository"
    )
PY

COMMAND=(
  python
  "$ENTRY"
  inference:g1-29dof-loco
  --task.model-path
  "$PRIMARY_ONNX_MODEL"
  --task.no-use-joystick
  --task.interface
  lo
)

if [[ "$CUSTOM_SECONDARY" -eq 1 ]]; then
  COMMAND+=(
    --secondary.task.model-path
    "$SECONDARY_ONNX_MODEL"
  )
fi

echo
echo "===== RESOLVED COMMAND ====="
printf '%q ' "${COMMAND[@]}"
echo

echo
echo "===== CONTROLS ====="
cat <<'EOF'
]       Activate policy actions
o       Stop policy
i       Default pose
=       Toggle walking and standing
w / s   Forward and backward
a / d   Lateral movement
q / e   Rotation
z       Zero velocity
EOF

if [[ "$CUSTOM_SECONDARY" -eq 1 ]]; then
  echo "x       Switch supplied primary / supplied secondary policy"
else
  echo "x       Switch supplied primary / bundled safety policy"
fi

if [[ "$CHECK_ONLY" -eq 1 ]]; then
  echo
  echo "$STEP | PASS | Artifact and source validation completed"
  exit 0
fi

[[ -r /dev/tty ]] ||
  fail "/dev/tty is unavailable"

mkdir -p "$LOG_DIR"

TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
POLICY_LABEL="$(basename "${PRIMARY_ONNX_MODEL%.onnx}")"

if [[ "$CUSTOM_SECONDARY" -eq 1 ]]; then
  POLICY_LABEL="${POLICY_LABEL}-vs-$(basename "${SECONDARY_ONNX_MODEL%.onnx}")"
fi

LOG_FILE="$LOG_DIR/${TIMESTAMP}-g1-policy-${POLICY_LABEL}.log"

echo
echo "log=$LOG_FILE"
echo "$STEP | RUNNING | Policy attached to the real terminal"
echo "Press ] to activate policy actions."

set +e
"${COMMAND[@]}" </dev/tty 2>&1 | tee "$LOG_FILE"
status=${PIPESTATUS[0]}
set -e

if [[ "$status" -ne 0 && "$status" -ne 120 && "$status" -ne 130 ]]; then
  fail "Policy exited with status $status"
fi
