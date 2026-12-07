#!/usr/bin/env bash
set -eu

if [[ $# != 1 ]]; then
    echo 'Usage: bash snapshot/ep64-b64/run.sh OUTPUT_DIR' >&2
    exit 2
fi

python_bin=${PYTHON:-python3}
snapshot=snapshot/ep64-b64
tools=designs/wse_parallel/tools
output=$1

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
    --full-step --capture-card0 --output "$output"
"$python_bin" "$tools/report_b64_full_step.py" --run "$output"
"$python_bin" "$tools/render_tiled_front5.py" --run "$output" \
    --templates "$snapshot/view_templates" --hide-pe
