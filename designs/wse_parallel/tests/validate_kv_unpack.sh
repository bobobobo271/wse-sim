#!/usr/bin/env bash
set -eu
cd "$(git rev-parse --show-toplevel)"
D="$(cd "${WSE_DEPS_ROOT:-../.wse-toolchains/wse8-decode}" && pwd)"
L="$(cd "${WSE_REFERENCE_ROOT:-docs/gates/logs}" && pwd)"
W=designs/wse_parallel
O=${2:-outputs/wse8-kv-unpack-validation}
PY="$D/venv/bin/python"
export PYTHONPATH="$D/pypto/python:$W:$W/frontend:$W/kernels:$W/tests:$W/tools"
export WSE_OWNER_REFERENCE_ROOT=${WSE_OWNER_REFERENCE_ROOT:-$L/wse8-activation-pack/final}
export WSE_ROPE_REFERENCE_ROOT=${WSE_ROPE_REFERENCE_ROOT:-$L/wse8-rope-native}
export WSE_WINDOW_REFERENCE_ROOT=${WSE_WINDOW_REFERENCE_ROOT:-$L/wse8-window-native}
export WSE_KV_UNPACK_REFERENCE_ROOT="$O"
mode=${1:-all}
case "$mode" in
    all|native|decode|score|functional|replay|contracts|host) ;;
    *) echo "usage: $0 {all|native|decode|score|functional|replay|contracts|host} [new-output]" >&2; exit 2 ;;
esac
mkdir -p "$O"
if [[ "$mode" == all || "$mode" == native ]]; then
    for rows in 64 65 128 129 130; do
        mkdir -p "$O/n$rows"
        for control in 'fit 1017 660' 'input 1059 660' 'short 1059 330' 'response 1059 1320' 'stress 1059 2640'; do
            read -r tag seed latency <<< "$control"
            "$PY" "$W/tests/kv_unpack_pipeline.py" --ssm "$D/ssm" --binary "$L/wse8-mhc-engram-core/wse_ssm_probe" \
                --rows "$rows" --seed "$seed" --latency "$latency" --output "$O/n$rows/$tag" > "$O/n$rows/$tag.log" 2>&1
        done
    done
fi
for stage in decode score; do
    if [[ "$mode" == all || "$mode" == "$stage" ]]; then
        bash "$W/tests/validate_query_index.sh" "$stage" "$O"
    fi
done
if [[ "$mode" == all || "$mode" == functional ]]; then
    "$PY" "$W/tools/run_decode.py" all --backend event-cost --deps-root "$D" \
        --config "$W/configs/deepseek_v41_flash_1017_wse8_fast.yaml" --batch-size 8 --context-len 127 \
        --decode-steps 3 --seed 1017 --value-mode functional --trace-level summary \
        --output "$O/b8-functional" > "$O/b8-functional.log" 2>&1
fi
if [[ "$mode" == all || "$mode" == replay ]]; then
    "$PY" "$W/tools/run_decode.py" simulate --backend event-cost --bundle "$O/b1-final/bundle" \
        --trace-level summary --output "$O/b1-replay" > "$O/b1-replay.log" 2>&1
    cmp "$O/b1-final/summary.json" "$O/b1-replay/summary.json"
    cmp "$O/b1-final/timed_trace.json" "$O/b1-replay/timed_trace.json"
fi
if [[ "$mode" == all || "$mode" == contracts ]]; then
    "$PY" "$W/tests/kv_unpack_storage_contract.py" --current "$O/b8-final" \
        --baseline "$WSE_WINDOW_REFERENCE_ROOT/b8-final" --output "$O/storage_contract.json" > "$O/storage_contract.log" 2>&1
fi
if [[ "$mode" == all || "$mode" == host ]]; then
    "$PY" "$W/tests/owner_core_accuracy.py" --bundle "$O/b8-final/bundle" --references "$L/wse8-moe-combine-core" \
        --kv-unpack-references "$O" --benchmark-kv-unpack --output "$O/host" > "$O/host.log" 2>&1
fi
