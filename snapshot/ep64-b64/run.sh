#!/usr/bin/env bash
set -eu

front5=false
if [[ ${1:-} == --front5 ]]; then
    front5=true
    shift
fi
if [[ $# == 0 || ( "$front5" == false && $# != 1 ) ]]; then
    echo 'Usage: bash snapshot/ep64-b64/run.sh [--front5] OUTPUT_DIR [front5 overrides]' >&2
    exit 2
fi

python_bin=${PYTHON:-python3}
snapshot=snapshot/ep64-b64
tools=designs/wse_parallel/tools
output=$1
shift
mode_args=(--full-step)
if "$front5"; then
    mode_args=(--layers 5 --hbm-pipeline-first-access
        --moe-adaptive-return-path --index-reuse-private-history --kv-split-compression-gate
        --index-query-overlap-compression --moe-early-expert-tile --engram-prefetch
        --moe-early-expert-index --moe-stream-return-tiles --attention-row-multicast
        --moe-router-split-k --moe-router-die-local --index-prefetch-immutable --swa-prefetch-history
        --kv-compression-split-k --expert-balanced-columns --mhc-distributed-norm
        --attention-stream-kv-queries --tree-plan-cache-entries 1024 --mhc-carried-mix
        --engram-segment-wkv-input --moe-dispatch-pair-hbm --moe-dispatch-four-way-hbm
        --index-early-prefix-score --index-keep-prefix-tile --moe-adaptive-dispatch-path
        --moe-replica-owner-server --decode-layer-wave-handoff --decode-layer-wave-ready-bank
        --attention-selected-kv-cache --moe-return-early-wave-priority --moe-return-ready-wave-priority
        --moe-independent-server-ports --index-keep-query-pairs)
fi

"$python_bin" -u "$tools/compare_tiled_decode.py" \
    --case matmul --fp8-dispatch --unicast-flight-overlap --mhc-split-k \
    --index-prefix-merge --index-full-scan-two-banks --moe-stripe-endpoints --moe-peer-return \
    --return-ready-order --index-hierarchical-topk --index-implicit-positions --attention-wo-b-split-k \
    --attention-moe-overlap --attention-owner-projection --moe-router-bank-tail --moe-receiver-append \
    --expert-decoded-panels --moe-shared-wave-overlap \
    --ssm-vector "$snapshot/vector_probe.json" \
    --ssm-native-e8m0 "$snapshot/native_e8m0_probe.json" \
    --moe-return-burst-payload-bytes 32760 --reference "$snapshot/reference.json" \
    --moe-return-source-sram --moe-return-sram-spill --swa-verify-reuse \
    --capture-card0 --output "$output" "${mode_args[@]}" "$@"
if ! "$front5"; then
    "$python_bin" "$tools/report_b64_full_step.py" --run "$output"
fi
if "$front5" && [[ $# != 0 ]]; then
    exit 0
fi
"$python_bin" "$tools/render_tiled_front5.py" --run "$output" \
    --templates "$snapshot/view_templates" --hide-pe
