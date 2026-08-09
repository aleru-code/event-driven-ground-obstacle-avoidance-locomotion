#!/usr/bin/env bash
set -Eeuo pipefail

TIMEOUT_SECONDS="${SMALL_FONTS_TIMEOUT_SECONDS:-90}"
START_TIME="$(date +%s)"
WINDOW_ID=""

command -v xdotool >/dev/null 2>&1 || exit 1

while true; do
    while IFS= read -r ID; do
        [[ -n "$ID" ]] || continue

        PID="$(xdotool getwindowpid "$ID" 2>/dev/null || true)"
        [[ -n "$PID" ]] || continue

        if ps -p "$PID" -o args= 2>/dev/null |
           grep -q 'run_sim\.py robot:g1-29dof'; then
            WINDOW_ID="$ID"
        fi
    done < <(
        xdotool search --name '^MuJoCo : MuJoCo Model$' 2>/dev/null || true
    )

    if [[ -n "$WINDOW_ID" ]]; then
        break
    fi

    NOW="$(date +%s)"

    if ((NOW - START_TIME >= TIMEOUT_SECONDS)); then
        exit 1
    fi

    sleep 1
done

# Wait until the native UI has finished rendering.
sleep 3

eval "$(xdotool getwindowgeometry --shell "$WINDOW_ID")"

[[ "${WIDTH:-0}" -gt 0 && "${HEIGHT:-0}" -gt 0 ]] || exit 1

# Select the first entry in MuJoCo's native Font menu.
FONT_X=$((WIDTH * 24 / 100))
FONT_Y=$((HEIGHT * 70 / 100))

xdotool windowactivate --sync "$WINDOW_ID"
sleep 1

xdotool mousemove --sync --window "$WINDOW_ID" "$FONT_X" "$FONT_Y"

sleep 1
xdotool mousedown 1
sleep 1
xdotool mousemove_relative --sync -- 0 60
sleep 1
xdotool mouseup 1
