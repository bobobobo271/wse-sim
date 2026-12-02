#!/usr/bin/env bash
set -eu
cd "$(git rev-parse --show-toplevel)"
D="$(cd "${WSE_DEPS_ROOT:-../.wse-toolchains/wse8-decode}" && pwd)"
W=designs/wse_parallel
L="$(cd "${WSE_REFERENCE_ROOT:-docs/gates/logs}" && pwd)"
M="$L/wse8-mhc-streams-native"
E="$L/wse8-engram-native"
P="$L/wse8-compressor-native"
I="$L/wse8-index-native"
O=${2:-outputs/wse8-query-index-validation}
F=${WSE_OWNER_REFERENCE_ROOT:-$O}
Q="$F/query-norm"
rope_args=()
if [[ -n "${WSE_ROPE_REFERENCE_ROOT:-}" ]]; then rope_args=(--rope-references "$WSE_ROPE_REFERENCE_ROOT"); fi
window_args=()
if [[ -n "${WSE_WINDOW_REFERENCE_ROOT:-}" ]]; then window_args=(--window-references "$WSE_WINDOW_REFERENCE_ROOT"); fi
kv_args=()
if [[ -n "${WSE_KV_UNPACK_REFERENCE_ROOT:-}" ]]; then kv_args=(--kv-unpack-references "$WSE_KV_UNPACK_REFERENCE_ROOT"); fi
index_pack_args=()
if [[ -n "${WSE_INDEX_PACK_REFERENCE_ROOT:-}" ]]; then index_pack_args=(--index-pack-references "$WSE_INDEX_PACK_REFERENCE_ROOT"); fi
dense_args=()
if [[ -n "${WSE_DENSE_PROJECTION_REFERENCE_ROOT:-}" ]]; then dense_args=(--dense-projection-references "$WSE_DENSE_PROJECTION_REFERENCE_ROOT"); fi
A="$L/wse8-mhc-engram-core"
T="$L/wse8-streamed-attention"
R="$L/wse8-local-packed"
S="$L/wse8-all-core-operators"
N="$L/wse8-router-core-production"
C="$L/wse8-moe-combine-core"
V="$L/wse8-token-selection"
H="$L/wse8-lm-head-native"
PY="$D/venv/bin/python"
export PYTHONPATH="$D/pypto/python:$W:$W/frontend:$W/kernels:$W/tests:$W/tools"

# These command-line validators retain a large acyclic workload graph.
# Keep reference counting, avoiding repeated cyclic-GC scans of the live graph.
score_python() {
    "$PY" -c 'import gc, runpy, sys; gc.disable(); sys.argv = sys.argv[1:]; runpy.run_path(sys.argv[0], run_name="__main__")' "$@"
}

mode=${1:-all}
case "$mode" in
    all|native|decode|score|host|compose|roundtrip) ;;
    *) echo "usage: $0 {all|native|decode|score|host|compose|roundtrip} [output]" >&2; exit 2 ;;
esac
mkdir -p "$O"
if [[ "$mode" == all || "$mode" == native ]]; then
    for kernel in query-norm:1280 index-proj-1-bf16:512 index-proj-1-bf16:5120 activation-pack:1280 activation-pack:5120 activation-pack:8192; do
        k=${kernel#*:}
        role=${kernel%:*}
        ref="$O/k$k"
        if [[ "$role" == query-norm ]]; then ref="$Q"; fi
        if [[ "$role" == activation-pack ]]; then ref="$O/activation/k$k"; fi
        mkdir -p "$ref"
        for control in 'fit 1017 660' 'input 1059 660' 'short 1059 330' 'response 1059 1320' 'stress 1059 2640'; do
            read -r tag seed latency <<< "$control"
            "$PY" "$W/tests/owner_core_pipeline.py" --ssm "$D/ssm" --binary "$A/wse_ssm_probe" \
                --kernel "$role" --input-features "$k" --seed "$seed" --latency "$latency" \
                --output "$ref/$tag" > "$ref/$tag.log" 2>&1
        done
    done
fi
for spec in 'b1 1 1' 'b8 8 3'; do
    read -r tag batch steps <<< "$spec"
    bundle="$O/$tag-final/bundle"
    if [[ "$mode" == all || "$mode" == decode ]]; then
        "$PY" "$W/tools/run_decode.py" all --backend event-cost --deps-root "$D" \
            --config "$W/configs/deepseek_v41_flash_1017_wse8_fast.yaml" --batch-size "$batch" \
            --context-len 127 --decode-steps "$steps" --seed 1017 --value-mode synthetic \
            --trace-level summary --output "$O/$tag-final" > "$O/$tag-final.log" 2>&1
    fi
    if [[ "$mode" == all || "$mode" == score ]]; then
        score_python "$W/tests/local_core_operator_accuracy.py" --bundle "$bundle" \
            --references "$A/references" --output "$O/local-$tag" > "$O/local-$tag.log" 2>&1
        score_python "$W/tests/swiglu_core_accuracy.py" --bundle "$bundle" \
            --calibration "$S/fused-fit-v2" --input-holdout "$S/fused-input" \
            --response-holdout "$S/fused-response" --output "$O/swiglu-$tag" > "$O/swiglu-$tag.log" 2>&1
        score_python "$W/tests/streamed_attention_accuracy.py" --bundle "$bundle" \
            --references "$T" --output "$O/attention-$tag" > "$O/attention-$tag.log" 2>&1
        score_python "$W/tests/packed_shard_accuracy.py" --bundle "$bundle" \
            --references "$R" --output "$O/packed-$tag" > "$O/packed-$tag.log" 2>&1
        score_python "$W/tests/router_core_accuracy.py" --bundle "$bundle" \
            --references "$N" --output "$O/router-$tag" > "$O/router-$tag.log" 2>&1
        score_python "$W/tests/owner_core_accuracy.py" --bundle "$bundle" \
            --references "$C" --token-references "$V" --head-references "$H" \
            --mhc-references "$M" --engram-gate-references "$E/engram-gate" \
            --activation-references "$F/activation" --query-norm-references "$Q" --index-projection-references "$F" "${rope_args[@]}" "${window_args[@]}" "${kv_args[@]}" "${index_pack_args[@]}" "${dense_args[@]}" \
            --compressor-references "$P" --output "$O/owner-$tag" > "$O/owner-$tag.log" 2>&1
        score_python "$W/tests/engram_panel_accuracy.py" --bundle "$bundle" --references "$E" \
            --output "$O/panel-$tag" > "$O/panel-$tag.log" 2>&1
        score_python "$W/tests/index_core_accuracy.py" --bundle "$bundle" --references "$I" \
            --output "$O/index-$tag" > "$O/index-$tag.log" 2>&1
        score_python "$W/tests/core_operator_inventory.py" --bundle "$bundle" \
            --evidence "$O/local-$tag/local_core_accuracy.json" \
            --evidence "$O/swiglu-$tag/swiglu_accuracy.json" \
            --evidence "$O/attention-$tag/attention_accuracy.json" \
            --evidence "$O/packed-$tag/packed_accuracy.json" \
            --evidence "$O/router-$tag/router_accuracy.json" \
            --evidence "$O/owner-$tag/owner_core_accuracy.json" \
            --evidence "$O/panel-$tag/engram_panel_accuracy.json" \
            --evidence "$O/index-$tag/index_accuracy.json" --output "$O/inventory-$tag" \
            > "$O/inventory-$tag.log" 2>&1
    fi
done
if [[ "$mode" == all || "$mode" == host ]]; then
    "$PY" "$W/tests/owner_core_accuracy.py" --bundle "$O/b1-final/bundle" --references "$C" \
        --activation-references "$F/activation" --query-norm-references "$Q" --index-projection-references "$F" "${rope_args[@]}" \
        --benchmark-query-norm --benchmark-index-projection --benchmark-activation --output "$O/host" > "$O/host.log" 2>&1
fi
if [[ "$mode" == all || "$mode" == compose ]]; then
    "$PY" "$W/tests/index_head_composition.py" --bundle "$O/b8-final/bundle" --ssm "$D/ssm" \
        --binary "$A/wse_ssm_probe" --output "$O/head-composition" > "$O/head-composition.log" 2>&1
fi
if [[ "$mode" == all || "$mode" == roundtrip ]]; then
    "$PY" "$W/tests/activation_roundtrip.py" --ssm "$D/ssm" --binary "$A/wse_ssm_probe" \
        --references "$O/activation" --output "$O/activation-roundtrip" > "$O/activation-roundtrip.log" 2>&1
fi
