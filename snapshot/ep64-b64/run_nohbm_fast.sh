#!/usr/bin/env bash
# Launch from the repository root. Keep timing separate from rendering and validation.
set -euo pipefail
usage() {
    echo 'Usage: bash snapshot/ep64-b64/run_nohbm_fast.sh {standalone-front5|latest|layout-front5|reuse-front5|reuse-step|probe|pipeline-front5|pipeline-step|pipeline-probe|probe-draft|local-front5|local-probe|local-step|pipeline-candidates|local-candidates|local-draft|local-early|local-engram|packet-front5|packet-step|packet-probe|packet-early|packet-engram|packet-draft|packet-late|packet-tail|local-late|ordered-early|ordered-engram|ordered-step|handoff-front5|handoff-early|handoff-engram|handoff-late|handoff-step|handoff-tail|both-tail|stream-front5|stream-early|stream-engram|stream-late|stream-tail|stream-step|balance-front5|balance-early|balance-engram|balance-late|balance-tail|balance-draft|balance-step|refresh-front5|refresh-early|refresh-engram|refresh-late|refresh-tail|refresh-draft|refresh-step|direct-step|direct-balance-step|direct-front5|fp8-step|fp8-front5|fabric-step|fabric-front5|split-step|ssm-step|split-front5|ssm-front5} OUTPUT_DIR' >&2
    exit 2
}
[[ $# == 2 ]] || usage
profile=latest
extra=()
case "$1" in
    split-step|ssm-step|split-front5|ssm-front5)
        export WSE_NATIVE_SCHEDULER=1
        extra+=(--pe-model "${1%%-*}")
        set -- "fabric-${1#*-}" "$2" ;;
esac
case "$1" in
    fabric-step|fabric-front5)
        extra+=(--port-gbps 112)
        set -- "fp8-${1#fabric-}" "$2" ;;
esac
case "$1" in
    fp8-step|fp8-front5)
        extra+=(--deepinfer-expert-fp8 snapshot/ep64-b64/fp4_fp8_probe.json)
        set -- "direct-${1#fp8-}" "$2" ;;
esac
case "$1" in
    direct-step|direct-front5|direct-balance-step)
        extra+=(--die-io-full-mesh)
        if [[ $1 == direct-balance-step ]]; then
            set -- balance-step "$2"
        else
            set -- "refresh-${1#direct-}" "$2"
        fi ;;
esac
case "$1" in
    refresh-front5|refresh-early|refresh-engram|refresh-late|refresh-tail|refresh-draft|refresh-step)
        if [[ $1 != refresh-draft ]]; then
            extra+=(--refresh-kv-pipeline --request-rings)
        fi
        case "$1" in
            refresh-front5|refresh-early|refresh-step) extra+=(--reuse-ring-late) ;;
        esac
        case "$1" in
            refresh-draft|refresh-step) extra+=(--draft-ring-late) ;;
        esac
        set -- "balance-${1#refresh-}" "$2" ;;
esac
case "$1" in
    balance-front5|balance-early|balance-engram|balance-late|balance-tail|balance-draft|balance-step)
        extra+=(--target-expert-a-prefetch --die-projection-layers 5 6 7 8 9 14)
        case "$1" in
            balance-draft|balance-step) extra+=(--draft-weight-prefetch) ;;
        esac
        case "$1" in
            balance-tail|balance-late) extra+=(--prefetch-weights --prefetch-late-weights --independent-weight-packets) ;;
            balance-step) extra+=(--prefetch-late-weights --independent-weight-packets) ;;
        esac
        set -- "stream-${1#balance-}" "$2" ;;
esac
case "$1" in
    stream-draft)
        extra+=(--kv-handoff packed --stream-expert-inputs --expert-unpack-rows 16)
        set -- packet-draft "$2" ;;
    stream-front5|stream-early|stream-engram|stream-late|stream-tail|stream-step)
        extra+=(--stream-expert-inputs --expert-unpack-rows 16)
        set -- "handoff-${1#stream-}" "$2" ;;
esac
# The packed KV handoff changes only the attention bank release dependency.
# The step and early windows inherit ordered L5-L9 weight prefetch.
case "$1" in
    both-tail)
        extra+=(--kv-handoff both)
        set -- packet-tail "$2" ;;
    handoff-front5|handoff-late|handoff-tail)
        extra+=(--kv-handoff packed)
        set -- "packet-${1#handoff-}" "$2" ;;
    handoff-early|handoff-engram|handoff-step)
        extra+=(--kv-handoff packed)
        set -- "ordered-${1#handoff-}" "$2" ;;
esac
case "$1" in
    standalone-front5) profile=standalone-front5 ;;
    latest|layout-front5) ;;
    reuse-front5|reuse-step|probe|pipeline-front5|pipeline-step|pipeline-probe|probe-draft|local-front5|local-probe|local-step|pipeline-candidates|local-candidates|local-draft|local-early|local-engram|packet-front5|packet-step|packet-probe|packet-early|packet-engram|packet-draft|packet-late|packet-tail|local-late|ordered-early|ordered-engram|ordered-step)
        extra+=(--layer-weight-reuse --reuse-index-groups --ring-multicast
               --short-index-merge --nohbm-index-query-multicast) ;;
    *) usage ;;
esac
if [[ $1 == pipeline-* || $1 == local-* || $1 == packet-* || $1 == ordered-* || $1 == probe-draft ]]; then
    extra+=(--draft-panels --draft-ring --candidate-banks --later-kv-fanout --early-up-reuse)
fi
if [[ $1 == local-* || $1 == packet-* || $1 == ordered-* ]]; then
    extra+=(--candidate-replicas --candidate-prefetch --overlap-queries)
fi
if [[ $1 == packet-* || $1 == ordered-* ]]; then
    extra+=(--nohbm-kv-reuse-engram-sram --nohbm-expanded-kv-waves 3
            --nohbm-expanded-kv-wave-ids 0 5 7 --pin-kv-layout --weight-chunk-bytes 524288)
fi
if [[ $1 == ordered-* ]]; then
    extra+=(--prefetch-weights)
fi
snap=snapshot/ep64-b64
export PYTHON=${PYTHON:-python3}
export PYTHONPATH="$PWD/designs/wse_parallel${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export WSE_NATIVE_SCHEDULER=${WSE_NATIVE_SCHEDULER:-1}
if [[ $WSE_NATIVE_SCHEDULER == 1 ]]; then
    "$PYTHON" designs/wse_parallel/tools/build_native_scheduler.py
elif [[ $WSE_NATIVE_SCHEDULER != 0 ]]; then
    echo 'WSE_NATIVE_SCHEDULER must be 0 or 1' >&2
    exit 2
fi
(cd "$snap/nohbm-inputs" && sha256sum -c sha256.txt)
opts=()
while IFS= read -r arg || [[ -n $arg ]]; do
    if [[ $arg == --full-step && ( $1 == layout-front5 || $1 == reuse-front5 || $1 == pipeline-front5 || $1 == local-front5 || $1 == packet-front5 ) ]]; then
        arg=--full-placement
    fi
    case "$arg" in
        trace.input.json|hot.input.json) arg="$snap/nohbm-inputs/$arg" ;;
    esac
    opts+=("$arg")
done <"$snap/$profile/options.txt"
opts+=("${extra[@]}")
mode=()
case "$1" in
    probe|*-probe) mode=(--probe-attention) ;;
    *-draft) mode=(--probe-draft) ;;
    *-candidates) mode=(--probe-candidates) ;;
    *-early) mode=(--probe-window 2 9) ;;
    *-tail) mode=(--probe-window 20 39) ;;
    *-late) mode=(--probe-window 20 24) ;;
    *-engram) mode=(--probe-window 8 15) ;;
esac
if (( ${#mode[@]} )); then
    exec bash "$snap/run.sh" --front5 "$2" --engram-wave-handoff --index-mx-prefix \
        --moe-elastic-return-switch --moe-server-relay-dispatch --moe-relay-duplicate-rows \
        --no-hbm designs/wse_parallel/configs/fixed_ep64/nohbm-ssd.json "${opts[@]}" "${mode[@]}"
fi
bash "$snap/run_nohbm_front5.sh" "$2" designs/wse_parallel/configs/fixed_ep64/nohbm-ssd.json "${opts[@]}"
if [[ $1 == latest || $1 == reuse-step || $1 == pipeline-step || $1 == local-step || $1 == packet-step || $1 == ordered-step ]]; then
    "$PYTHON" designs/wse_parallel/tools/report_b64_full_step.py --run "$2"
else
    "$PYTHON" designs/wse_parallel/tools/verify_nohbm_front5.py --run "$2" --baseline "$snap/standalone-front5/summary.json"
fi
