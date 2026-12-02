#!/usr/bin/env bash
set -eu
cd "$(git rev-parse --show-toplevel)"
D="$(cd "${WSE_DEPS_ROOT:-../.wse-toolchains/wse8-decode}" && pwd)"
L="$(cd "${WSE_REFERENCE_ROOT:-docs/gates/logs}" && pwd)"
W=designs/wse_parallel
O=${2:-outputs/wse8-dense-projection-validation}
PY="$D/venv/bin/python"
export PYTHONPATH="$D/pypto/python:$W:$W/frontend:$W/kernels:$W/tests:$W/tools"
export WSE_OWNER_REFERENCE_ROOT=${WSE_OWNER_REFERENCE_ROOT:-$L/wse8-activation-pack/final}
export WSE_ROPE_REFERENCE_ROOT=${WSE_ROPE_REFERENCE_ROOT:-$L/wse8-rope-native}
export WSE_WINDOW_REFERENCE_ROOT=${WSE_WINDOW_REFERENCE_ROOT:-$L/wse8-window-native}
export WSE_KV_UNPACK_REFERENCE_ROOT=${WSE_KV_UNPACK_REFERENCE_ROOT:-$L/wse8-kv-unpack-native}
export WSE_INDEX_PACK_REFERENCE_ROOT=${WSE_INDEX_PACK_REFERENCE_ROOT:-$L/wse8-index-pack-native}
export WSE_DENSE_PROJECTION_REFERENCE_ROOT=${WSE_DENSE_PROJECTION_REFERENCE_ROOT:-$O}
mode=${1:-all}
case "$mode" in
    all|native|decode|score|functional|replay|contracts|host) ;;
    *) echo "usage: $0 {all|native|decode|score|functional|replay|contracts|host} [output]" >&2; exit 2 ;;
esac
mkdir -p "$O"
if [[ "$mode" == all || "$mode" == native ]]; then
    for spec in 'fp8 1280 30' 'fp8 1280 31' 'fp8 1280 240' 'fp8 1280 241' 'fp8 5120 3' 'fp8 5120 4' 'fp8 5120 9' 'fp8 5120 10' 'fp8 8192 37' 'fp8 8192 38' 'bf16 4096 60' 'bf16 4096 61'; do
        read -r precision k n <<< "$spec"
        folder="$O/$precision-k$k-n$n"
        mkdir -p "$folder"
        for control in 'fit16 1017 660' 'input 1059 660' 'short 1059 330' 'response 1059 1320' 'stress 1059 2640'; do
            read -r tag seed latency <<< "$control"
            # Complete references may be reused; score rechecks their provenance,
            # independent input/output bytes and exact production PyPTO source.
            if [[ -f "$folder/$tag/validation.json" ]]; then continue; fi
            "$PY" "$W/tests/dense_projection_pipeline.py" --ssm "$D/ssm" --binary "$L/wse8-mhc-engram-core/wse_ssm_probe" \
                --precision "$precision" --k "$k" --n "$n" --seed "$seed" --latency "$latency" \
                --output "$folder/$tag" > "$folder/$tag.log" 2>&1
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
    for tag in b1 b8; do
        "$PY" "$W/tools/run_decode.py" simulate --backend event-cost --bundle "$O/$tag-final/bundle" \
            --trace-level summary --output "$O/$tag-replay" > "$O/$tag-replay.log" 2>&1
        cmp "$O/$tag-final/summary.json" "$O/$tag-replay/summary.json"
        cmp "$O/$tag-final/timed_trace.json" "$O/$tag-replay/timed_trace.json"
    done
fi
if [[ "$mode" == all || "$mode" == contracts ]]; then
    "$PY" "$W/tests/dense_projection_contract.py" --bundle "$O/b1-final/bundle" --baseline "$WSE_INDEX_PACK_REFERENCE_ROOT/b1-final" --output "$O/contracts.json" > "$O/contracts.log" 2>&1
fi
if [[ "$mode" == all || "$mode" == host ]]; then
    "$PY" "$W/tests/owner_core_accuracy.py" --bundle "$O/b1-final/bundle" --references "$L/wse8-moe-combine-core" \
        --dense-projection-references "$WSE_DENSE_PROJECTION_REFERENCE_ROOT" --benchmark-dense-projection --output "$O/host" > "$O/host.log" 2>&1
fi
