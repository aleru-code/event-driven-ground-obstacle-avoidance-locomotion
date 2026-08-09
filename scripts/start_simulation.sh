#!/usr/bin/env bash
# HOLOHI Classic MuJoCo launcher with controlled shutdown, portable paths,
# compact fonts, runtime logging, and an optional deterministic uneven tile.
set -Eeuo pipefail

STEP="START_SIMULATION"
CHECK_ONLY=0
FORCE=0
UNEVEN_TEST=0

fail() {
    local message="${1:-Unknown failure}"
    echo
    echo "$STEP | FAIL | $message"
    exit 1
}

usage() {
    cat <<'EOF'
Usage:
  ./scripts/start_simulation.sh [uneven_test] [--check] [--force]

Modes:
  uneven_test
      Launch one deterministic 6 m x 6 m rough-terrain tile.

The 50 percent HUD and native MuJoCo UI fonts are enabled by default.

Environment:
  HOLOSOMA_TRAINING_PYTHON
      Optional path to the Python interpreter in the working Holosoma
      training environment.

  HOLOSOMA_RUNTIME_LOG_DIR
      Optional directory for runtime logs.

Options:
  --check
      Validate paths, imports, source selection, and the resolved command
      without launching MuJoCo.

  --force
      Launch even when another G1 run_sim.py process is detected.
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --check)
            CHECK_ONLY=1
            ;;
        --force)
            FORCE=1
            ;;
        uneven_test)
            UNEVEN_TEST=1
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            usage
            fail "Unknown argument: $1"
            ;;
    esac

    shift
done

SCRIPT_DIR="$(
    cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &&
    pwd
)"

REPO_ROOT="$(
    cd -- "$SCRIPT_DIR/.." &&
    pwd
)"

ENTRY="$REPO_ROOT/src/holosoma/holosoma/run_sim.py"
SOURCE_ROOT="$REPO_ROOT/src/holosoma"
LOG_DIR="${HOLOSOMA_RUNTIME_LOG_DIR:-$REPO_ROOT/logs/runtime}"
SMALL_FONTS_HELPER="$REPO_ROOT/scripts/set_mujoco_small_fonts.sh"

TRAINING_PYTHON="${HOLOSOMA_TRAINING_PYTHON:-}"

if [[ -z "$TRAINING_PYTHON" &&
      -x "$REPO_ROOT/.venv/hsmujoco/bin/python" ]]; then
    TRAINING_PYTHON="$REPO_ROOT/.venv/hsmujoco/bin/python"
fi

[[ -n "$TRAINING_PYTHON" ]] ||
    fail "Set HOLOSOMA_TRAINING_PYTHON or create .venv/hsmujoco"

TRAINING_PYTHON_DIR="$(
    cd -P -- "$(dirname -- "$TRAINING_PYTHON")" &&
    pwd
)"
TRAINING_PYTHON="$TRAINING_PYTHON_DIR/$(basename -- "$TRAINING_PYTHON")"

[[ -x "$TRAINING_PYTHON" ]] ||
    fail "Training Python is not executable: $TRAINING_PYTHON"

[[ -f "$ENTRY" ]] ||
    fail "Missing simulator entry point: $ENTRY"

[[ -x "$SMALL_FONTS_HELPER" ]] ||
    fail "Missing executable small-font helper: $SMALL_FONTS_HELPER"

NATIVE_SMALL_FONTS=1

if ! command -v xdotool >/dev/null 2>&1; then
    NATIVE_SMALL_FONTS=0
fi

if [[ "$FORCE" -ne 1 ]] &&
   pgrep -af '[r]un_sim\.py.*robot:g1-29dof' >/dev/null; then
    pgrep -af '[r]un_sim\.py.*robot:g1-29dof' || true
    fail "A G1 simulator process is already active"
fi

export PYTHONPATH="$SOURCE_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1

echo "$STEP | START"
echo "repository=$REPO_ROOT"
echo "training_python=$TRAINING_PYTHON"
echo "pythonpath_source=$SOURCE_ROOT"

REPO_ROOT="$REPO_ROOT" \
"$TRAINING_PYTHON" <<'PY'
import os
from pathlib import Path

import holosoma
import mujoco
import torch

try:
    import warp
except ModuleNotFoundError:
    warp = None

repo = Path(os.environ["REPO_ROOT"]).resolve()
source = Path(holosoma.__file__).resolve()

print(f"holosoma_file={source}")
print(f"source_is_repository={source.is_relative_to(repo)}")
print(f"mujoco_version={mujoco.__version__}")
print(f"torch_version={torch.__version__}")
print(f"torch_cuda_available={torch.cuda.is_available()}")
print(f"warp_version={getattr(warp, '__version__', 'not-installed')}")

if not source.is_relative_to(repo):
    raise SystemExit("Holosoma did not load from the wrapper repository")
PY

COMMAND=(
    "$TRAINING_PYTHON"
    "$ENTRY"
    robot:g1-29dof
)

if [[ "$UNEVEN_TEST" -eq 1 ]]; then
    COMMAND+=(
        terrain:terrain-locomotion-mix
        --terrain.terrain-term.num-rows
        1
        --terrain.terrain-term.num-cols
        1
        --terrain.terrain-term.terrain-length
        6.0
        --terrain.terrain-term.terrain-width
        6.0
        --terrain.terrain-term.border-size
        2
        --terrain.terrain-term.terrain-config.flat
        0.0
        --terrain.terrain-term.terrain-config.rough
        1.0
        --terrain.terrain-term.terrain-config.low-obstacles
        0.0
        --terrain.terrain-term.terrain-config.smooth-slope
        0.0
        --terrain.terrain-term.terrain-config.rough-slope
        0.0
        --terrain.terrain-term.spawn.randomize-tiles
        False
        --terrain.terrain-term.spawn.xy-offset-range
        0.0
        --terrain.terrain-term.spawn.query-terrain-height
        True
        --terrain.terrain-term.spawn.use-grid-sampling
        True
        --terrain.terrain-term.spawn.grid-size
        3
        --terrain.terrain-term.spawn.grid-spacing
        0.2
        --simulator.config.virtual-gantry.point
        '[3.0,3.0,3.0]'
    )
fi

COMMAND+=(
    --simulator.config.bridge.interface
    lo
)

echo
echo "===== RESOLVED COMMAND ====="
printf '%q ' "${COMMAND[@]}"
echo
echo "small_fonts=ENABLED"

if [[ "$NATIVE_SMALL_FONTS" -eq 1 ]]; then
    echo "native_ui_small_fonts=ENABLED"
else
    echo "native_ui_small_fonts=UNAVAILABLE (xdotool not installed)"
fi

if [[ "$UNEVEN_TEST" -eq 1 ]]; then
    echo "terrain_mode=uneven_test"
    echo "virtual_gantry=[3.0,3.0,3.0]"
else
    echo "terrain_mode=configuration_default"
    echo "virtual_gantry=configuration_default"
fi

echo "bridge_interface=lo"

if [[ "$CHECK_ONLY" -eq 1 ]]; then
    echo
    echo "$STEP | PASS | Static runtime validation completed"
    exit 0
fi

mkdir -p "$LOG_DIR"

TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
LOG_FILE="$LOG_DIR/${TIMESTAMP}-g1-mujoco-simulator.log"

echo
echo "log=$LOG_FILE"
echo "$STEP | RUNNING | Simulator attached to this terminal"
echo "$STEP | INFO | Ctrl+C requests controlled simulator shutdown"

# Run MuJoCo in its own session/process group.
#
# This prevents terminal SIGINT from reaching the native MuJoCo/OpenGL
# process directly. The wrapper receives Ctrl+C and requests shutdown
# using SIGTERM instead.
: > "$LOG_FILE"

SIM_PID=""
FONT_HELPER_PID=""
INTERRUPTED=0

stop_simulator() {
    INTERRUPTED=1

    if [[ -n "$FONT_HELPER_PID" ]] &&
       kill -0 "$FONT_HELPER_PID" 2>/dev/null; then
        kill -TERM "$FONT_HELPER_PID" 2>/dev/null || true
    fi

    if [[ -n "$SIM_PID" ]] &&
       kill -0 "$SIM_PID" 2>/dev/null; then
        # SIM_PID is also the process-group ID because the launcher below
        # calls os.setsid() before exec'ing run_sim.py.
        kill -TERM -- "-$SIM_PID" 2>/dev/null ||
            kill -TERM "$SIM_PID" 2>/dev/null ||
            true
    fi
}

trap 'stop_simulator SIGINT' INT
trap 'stop_simulator SIGTERM' TERM

"$TRAINING_PYTHON" -c '
import os
import sys

os.setsid()
os.execv(sys.argv[1], sys.argv[1:])
' "${COMMAND[@]}" >"$LOG_FILE" 2>&1 &

SIM_PID=$!

echo "simulator_pid=$SIM_PID"

if [[ "$NATIVE_SMALL_FONTS" -eq 1 ]]; then
    "$SMALL_FONTS_HELPER" >>"$LOG_FILE" 2>&1 &
    FONT_HELPER_PID=$!
fi

# Mirror the runtime log back to this terminal while the simulator runs.
tail --pid="$SIM_PID" -n +1 -f "$LOG_FILE" &
TAIL_PID=$!

set +e

wait "$SIM_PID"
status=$?

# A trapped signal can interrupt Bash's first wait before the child has
# actually terminated. Reap it explicitly if it still exists.
if kill -0 "$SIM_PID" 2>/dev/null; then
    wait "$SIM_PID"
    status=$?
fi

wait "$TAIL_PID" 2>/dev/null || true

if [[ -n "$FONT_HELPER_PID" ]] &&
   kill -0 "$FONT_HELPER_PID" 2>/dev/null; then
    kill -TERM "$FONT_HELPER_PID" 2>/dev/null || true
fi

wait "$FONT_HELPER_PID" 2>/dev/null || true

set -e

trap - INT TERM

if kill -0 "$SIM_PID" 2>/dev/null; then
    echo "$STEP | STOP | SIGTERM timeout; using SIGKILL fallback"

    kill -KILL -- "-$SIM_PID" 2>/dev/null ||
        kill -KILL "$SIM_PID" 2>/dev/null ||
        true

    sleep 0.2
fi

if kill -0 "$SIM_PID" 2>/dev/null; then
    fail "Simulator process remains active after shutdown"
fi

if [[ "$INTERRUPTED" -eq 1 ]]; then
    exit 0
fi

if [[ "$status" -ne 0 ]]; then
    fail "Simulator exited with status $status"
fi

echo
echo "$STEP | PASS | Simulator exited cleanly"
