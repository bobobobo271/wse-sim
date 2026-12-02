#!/usr/bin/env bash
set -eu
cd "$(git rev-parse --show-toplevel)"
D="$(cd "${WSE_DEPS_ROOT:-../.wse-toolchains/wse8-decode}" && pwd)"
L="$(cd "${WSE_REFERENCE_ROOT:-docs/gates/logs}" && pwd)"
W=designs/wse_parallel
O=${2:-outputs/wse8-index-pack-validation}
PY="$D/venv/bin/python"
export PYTHONPATH="$D/pypto/python:$W:$W/frontend:$W/kernels:$W/tests:$W/tools"
export WSE_OWNER_REFERENCE_ROOT=${WSE_OWNER_REFERENCE_ROOT:-$L/wse8-activation-pack/final}
export WSE_ROPE_REFERENCE_ROOT=${WSE_ROPE_REFERENCE_ROOT:-$L/wse8-rope-native}
export WSE_WINDOW_REFERENCE_ROOT=${WSE_WINDOW_REFERENCE_ROOT:-$L/wse8-window-native}
export WSE_KV_UNPACK_REFERENCE_ROOT=${WSE_KV_UNPACK_REFERENCE_ROOT:-$L/wse8-kv-unpack-native}
export WSE_INDEX_PACK_REFERENCE_ROOT="$O"
mode=${1:-all}
case "$mode" in
    all|native|positions|decode|score|functional|replay|contracts|host) ;;
    *) echo "usage: $0 {all|native|positions|decode|score|functional|replay|contracts|host} [new-output]" >&2; exit 2 ;;
esac
mkdir -p "$O"
if [[ "$mode" == all || "$mode" == native ]]; then
    for role in source query; do
        folder=source
        if [[ "$role" == query ]]; then folder=query-fixed; fi
        mkdir -p "$O/$folder"
        for control in 'fit 1017 660' 'input 1059 660' 'short 1059 330' 'response 1059 1320' 'stress 1059 2640'; do
            read -r tag seed latency <<< "$control"
            "$PY" "$W/tests/index_pack_pipeline.py" --ssm "$D/ssm" --binary "$L/wse8-mhc-engram-core/wse_ssm_probe" \
                --role "$role" --seed "$seed" --latency "$latency" --output "$O/$folder/$tag" > "$O/$folder/$tag.log" 2>&1
        done
    done
    "$PY" "$W/tests/assemble_initialization.py" --ssm "$D/ssm" --output "$O/initialization" > "$O/initialization.log" 2>&1
fi
if [[ "$mode" == all || "$mode" == positions ]]; then
    for spec in 'query 128 2' 'query 129 2' 'source 127 1' 'source 128 1' 'source 129 1' 'source 129 2'; do
        read -r role position ratio <<< "$spec"
        "$PY" "$W/tests/index_pack_pipeline.py" --ssm "$D/ssm" --binary "$L/wse8-mhc-engram-core/wse_ssm_probe" \
            --role "$role" --position "$position" --ratio "$ratio" --seed 1059 --latency 660 \
            --output "$O/positions/$role-p$position-r$ratio" > "$O/$role-p$position-r$ratio.log" 2>&1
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
    for tag in b1 b8; do
        "$PY" "$W/tools/run_decode.py" simulate --backend event-cost --bundle "$O/$tag-final/bundle" \
            --trace-level summary --output "$O/$tag-replay" > "$O/$tag-replay.log" 2>&1
        cmp "$O/$tag-final/summary.json" "$O/$tag-replay/summary.json"
        cmp "$O/$tag-final/timed_trace.json" "$O/$tag-replay/timed_trace.json"
    done
fi
if [[ "$mode" == all || "$mode" == contracts ]]; then
    "$PY" "$W/tests/index_pack_storage_contract.py" --current "$O/b8-final" \
        --baseline "$WSE_KV_UNPACK_REFERENCE_ROOT/b8-final" --references "$O" --output "$O/storage_contract.json" > "$O/storage_contract.log" 2>&1
fi
if [[ "$mode" == all || "$mode" == host ]]; then
    "$PY" "$W/tests/owner_core_accuracy.py" --bundle "$O/b8-final/bundle" --references "$L/wse8-moe-combine-core" \
        --index-pack-references "$O" --benchmark-index-pack --output "$O/host" > "$O/host.log" 2>&1
fi
