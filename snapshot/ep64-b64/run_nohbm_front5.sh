#!/usr/bin/env bash
set -eu

output=${1:?usage: bash snapshot/ep64-b64/run_nohbm_front5.sh OUTPUT_DIR [SSD_PROFILE [OPTIONS...]]}
ssd=${2:-designs/wse_parallel/configs/fixed_ep64/nohbm-ssd.json}
if [[ $# -gt 1 ]]; then shift 2; else shift; fi
python_bin=${PYTHON:-../.wse-toolchains/wse8-decode/venv/bin/python}
tools=designs/wse_parallel/tools

PYTHON="$python_bin" bash snapshot/ep64-b64/run.sh --front5 "$output" \
  --engram-wave-handoff --index-mx-prefix --moe-elastic-return-switch \
  --moe-server-relay-dispatch --moe-relay-duplicate-rows --no-hbm "$ssd" "$@"
"$python_bin" "$tools/render_tiled_front5.py" --run "$output" \
  --templates snapshot/ep64-b64/view_templates --hide-pe
"$python_bin" "$tools/probe_nohbm_kv.py" --ssd "$ssd" --output "$output/kv_pressure_replay.json"
