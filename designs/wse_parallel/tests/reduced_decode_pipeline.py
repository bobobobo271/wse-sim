#!/usr/bin/env python3
"""Full 40-layer control/state diagnostic, real PyPTO and native SSM execution.

B=1, hidden32, E16/top6, vocab64, initial history127. Compression/index source
topology is unchanged. Dense attention/expert arithmetic is explicitly FP32;
packed KV/index and FP8 Engram execute their declared conversions. This is an
intermediate integration gate, not the requested checkpoint-precision gate.
"""
import argparse
import json
from pathlib import Path
import subprocess
import re

import numpy as np
from packed_kv_pipeline import Source, GraphLowering, validate
from quant_graph import cast
from index_graph import append_ranks
from engram_graph import append_hash, append_engram
from layer_graph import layer_source
from shared_attention_graph import shared_extra
from layer_pipeline import export as layer_case
from decode_reference import AttentionState, EngramState, mm, rms, bf
from partition_graph import export as partition
from model_parameters import immutable_parameter
from streaming_parser import parse_generated_program
from artifact_io import digest as file_digest


def functional_case(a):
    if a.context_len != 127 or a.steps not in (1, 3):
        raise ValueError(
            "integration gate currently supports context127 and one/three steps"
        )
    tp = getattr(a, "tensor_parallel", 1)
    expert_count = getattr(a, "experts", 16)
    s = Source(tensor_parallel=tp)
    data = {}
    oracle = {}
    checks = []
    layer_records = []
    token_records = []
    rng = np.random.default_rng(a.seed)
    embedding = bf(rng.integers(-15, 16, (64, 32)).astype(np.float32) / 16)
    head = bf(rng.integers(-15, 16, (32, 64)).astype(np.float32) / 16)
    s.param("embedding", (64, 32))
    s.param("head", (32, 64))
    s.param("initial_token", (1, 1), "INT32")
    s.param("token_map", (64, 1), "INT64")
    s.param("hash_history", (1, 4), "INT64")
    token_map = (np.arange(64, dtype=np.int64) * 7) % 64
    data.update(
        embedding=embedding,
        head=head,
        initial_token=np.array([[getattr(a, "initial_token", 5)]], "<i4").tobytes(),
        token_map=token_map.astype("<i8").tobytes(),
        hash_history=np.array([[53, 11, 7, 19]], "<i8").tobytes(),
    )
    expand = s.constant("copy_expand", (4, 1), [[1.0]] * 4)
    initial_pre = s.constant("initial_pre", (1, 4), [[1.0, 0.0, 0.0, 0.0]])
    gamma = s.constant("head_gamma", (1, 32), [[1.0] * 32])
    vocab_ids = s.constant("vocab_ids", (64, 1), [[float(i)] for i in range(64)])
    zeros = s.constant("vocab_zeros", (64, 1), [[0.0]] * 64)
    attention = AttentionState(a.seed, a.context_len, a.steps, a.packed_swa)
    engrams = {layer: EngramState(layer, a.seed) for layer in (1, 14)}
    swa = {}
    kv = {}
    index = {}
    compressor = {}
    ranks = None
    candidates = None
    history = "hash_history"
    past = [53, 11, 7, 19]
    token = getattr(a, "initial_token", 5)
    token_tensor = "initial_token"

    def merge(fragment, prefix, values, bindings):
        bindings = dict(bindings)
        stable = re.sub(r"^step\d+_", "", prefix)
        for declaration in fragment.params:
            name = declaration.split(":", 1)[0]
            if name in bindings or not immutable_parameter(name):
                continue
            key = stable + name
            value = values[name]
            if key in data:
                equal = (
                    data[key] == value
                    if isinstance(value, bytes)
                    else np.array_equal(data[key], value)
                )
                if not equal:
                    raise ValueError(
                        "decode step changed immutable model parameter: " + key
                    )
            else:
                dtype = re.search(r"pl\.(\w+)\]$", declaration)[1]
                s.param(key, fragment.shapes[name], dtype)
                data[key] = value
            bindings[name] = key
        names = s.import_fragment(fragment, prefix, bindings)
        for param in fragment.params:
            name = param.split(":", 1)[0]
            if name not in bindings and name not in fragment.constants:
                data[names[name]] = values[name]
        return names

    def check_value(name, value, producer=None, dtype="<f4"):
        oracle[name] = np.asarray(value, dtype=dtype)
        checks.append({"tensor": name, "producer": producer or name, "dtype": dtype})

    for step in range(a.steps):
        position = a.context_len + step
        prefix = f"step{step}_"
        token_index = s.op(
            prefix + "token_index", f"pl.read({token_tensor}, [0, 0])", (1, 1)
        )
        embed = s.op(
            prefix + "embedding",
            f"pl.view(embedding, [1, 32], [{token_index}, 0])",
            (1, 32),
        )
        hidden_name = s.op(prefix + "hidden", f"pl.mul({expand}, {embed})", (4, 32))
        hidden = np.repeat(embedding[[token]], 4, axis=0)
        pre = np.array([[1.0, 0.0, 0.0, 0.0]], np.float32)
        pre_name = initial_pre
        old = s.op(
            prefix + "history_old", f"pl.view({history}, [1, 3], [0, 0])", (1, 3)
        )
        shifted = s.op(
            prefix + "history_shift", f"pl.assemble({history}, {old}, [0, 1])", (1, 4)
        )
        compressed = s.op(
            prefix + "compressed_token",
            f"pl.view(token_map, [1, 1], [{token_index}, 0])",
            (1, 1),
        )
        history = s.op(
            prefix + "history", f"pl.assemble({shifted}, {compressed}, [0, 0])", (1, 4)
        )
        past = [int(token_map[token])] + past[:3]
        for layer in range(40):
            lp = f"{prefix}layer{layer}_"
            if layer in engrams:
                eg = engrams[layer]
                f = Source(tensor_parallel=tp)
                f.param("x", (4, 32))
                f.param("tokens", (1, 4), "INT64")
                f.param("multipliers", (1, 4), "INT64")
                ids = append_hash(f, "hash", "tokens", "multipliers", eg.primes)
                ex = cast(f, "input_bf16", "x", "BF16")
                ex = cast(f, "input_fp32", ex, "FP32")
                result = append_engram(f, "engram", ex, ids, eg.total)
                hidden, expected_hashes = eg.evaluate(hidden, past)
                names = merge(
                    f, lp + "eg_", eg.data, {"x": hidden_name, "tokens": history}
                )
                hidden_name = names[result]
                for name, value in zip(ids, expected_hashes, strict=True):
                    check_value(names[name], [[value]], dtype="<i8")
            extra = attention.data(layer, position)
            source = max((x for x in (2, 8, 14, 20) if x <= layer), default=None)
            capacity = (a.context_len + a.steps) // (2 if layer < 20 else 1)

            def source_fn(experts, pos, layer_id=layer, cache_capacity=capacity):
                callback = (
                    (
                        lambda t, activation, q: shared_extra(
                            t,
                            activation,
                            q,
                            pos,
                            layer_id,
                            attention.selected,
                            cache_capacity,
                        )
                    )
                    if layer_id >= 2
                    else None
                )
                return layer_source(
                    experts,
                    pos,
                    callback,
                    return_builder=True,
                    quantized_moe=a.quantized_moe,
                    packed_swa=a.packed_swa,
                    tensor_parallel=tp,
                    expert_count=expert_count,
                )

            values, expected, experts, fragment = layer_case(
                None,
                a.ssm,
                position,
                a.seed + layer * 101,
                extra_data=extra,
                reference_fn=lambda d, pos, layer_id=layer: attention.evaluate(
                    layer_id, d, pos
                ),
                source_fn=source_fn,
                layer_id=layer,
                initial_hidden=hidden,
                initial_pre=pre,
                return_case=True,
                expert_count=expert_count,
                quantized_moe=a.quantized_moe,
                packed_swa=a.packed_swa,
            )
            bindings = {"residual": hidden_name, "pre_mix": pre_name}
            if layer in swa:
                if a.packed_swa:
                    bindings.update(swa[layer])
                else:
                    bindings["cache"] = swa[layer]
            if source is not None:
                if source in kv:
                    bindings.update(kv[source])
                if layer in (2, 8, 14, 20, 24, 28, 32, 36) and source in index:
                    bindings.update(index[source])
                if layer not in (2, 8, 14, 20, 24, 28, 32, 36):
                    bindings["shared_ranks"] = ranks
                if layer in compressor:
                    bindings.update(compressor[layer])
                if layer in (24, 28, 32, 36):
                    bindings["shared_candidates"] = candidates
            names = merge(fragment, lp, values, bindings)
            if a.packed_swa:
                swa[layer] = {
                    "cache_packed": names["cache_packed_updated"],
                    "cache_scales": names["cache_scales_updated"],
                }
                for field in ("cache_packed_updated", "cache_scales_updated"):
                    check_value(names[field], expected[field], dtype="|u1")
            else:
                swa[layer] = names["kv_updated"]
            if source is not None:
                kv[source] = {
                    k: names.get(
                        (
                            "compressed_cache_updated"
                            if k == "compressed_cache"
                            else "compressed_scales_updated"
                        ),
                        names[k],
                    )
                    for k in ("compressed_cache", "compressed_scales")
                }
                if layer in (2, 8, 14, 20, 24, 28, 32, 36):
                    ranks = names["index_ranks"]
                    index[source] = {
                        k: names.get(
                            (
                                "index_cache_updated"
                                if k == "index_cache"
                                else "index_scales_updated"
                            ),
                            names[k],
                        )
                        for k in ("index_cache", "index_scales")
                    }
                    check_value(ranks, expected["index_ranks"])
                if layer in (2, 8, 14):
                    compressor[layer] = {
                        k: names[
                            (
                                "compressor_step_kv_state"
                                if k == "compressor_kv_state"
                                else "compressor_step_score_state"
                            )
                        ]
                        for k in ("compressor_kv_state", "compressor_score_state")
                    }
                if layer == 20:
                    candidates = names["candidate_keep"]
            hidden_name = names["layer_hidden"]
            pre_name = names["hc_ffn_pre"]
            hidden = expected["layer_hidden"]
            pre = expected["hc_ffn_pre"]
            check_value(
                names["router_ranks"],
                expected["router_ranks"],
                names["routing_weights"],
            )
            oracle[names["layer_output"]] = expected["layer_output"]
            layer_records.append(
                {
                    "step": step,
                    "position": position,
                    "layer": layer,
                    "experts": experts,
                    "kv_source": source,
                    "index_source": max(
                        (i for i in (2, 8, 14, 20, 24, 28, 32, 36) if i <= layer),
                        default=None,
                    ),
                    "selected_kv": (
                        attention.selected.copy() if source is not None else []
                    ),
                    "output": names["layer_output"],
                }
            )
        collapse = s.op(
            prefix + "head_collapse", f"pl.matmul({pre_name}, {hidden_name})", (1, 32)
        )
        normalized = s.rms(prefix + "head_norm", collapse, gamma)
        logits = s.op(prefix + "logits", f"pl.matmul({normalized}, head)", (1, 64))
        rank = append_ranks(s, prefix + "vocab_ranks", logits, 64)
        chosen = s.select(prefix + "chosen", rank, zeros, vocab_ids, zeros, 0)
        chosen_row = s.op(
            prefix + "chosen_row", f"pl.transpose({chosen}, axis1=0, axis2=1)", (1, 64)
        )
        fp = s.op(prefix + "token_fp32", f"pl.row_sum({chosen_row})", (1, 1))
        token_tensor = cast(s, prefix + "token", fp, "INT32")
        expected_logits = mm(rms(mm(pre, hidden), np.ones((1, 32), np.float32)), head)
        token = int(np.argmax(expected_logits))
        token_records.append(token)
        check_value(token_tensor, [[token]], dtype="<i4")
        oracle[logits] = expected_logits
    return (
        s,
        data,
        oracle,
        checks,
        layer_records,
        token_records,
        expected_logits,
        logits,
    )


def export_bundle(a):
    s, data, oracle, checks, layer_records, token_records, expected_logits, logits = (
        functional_case(a)
    )
    data.update({k: np.array(v, np.float32) for k, v in s.constants.items()})
    source = s.render(logits, "ReducedDecode40")
    bundle = a.output / "frontend/bundle"
    core = bundle / "core0"
    address_space = (
        {"code_start": 0x9000000, "backing_bytes": 256 << 20}
        if a.steps == 3 or a.quantized_moe or a.packed_swa
        else {}
    )
    if a.steps == 3 and (a.quantized_moe or a.packed_swa):
        address_space = {"code_start": 384 << 20, "backing_bytes": 768 << 20}
    GraphLowering(
        parse_generated_program(source),
        a.ssm,
        data,
        core,
        observations=oracle.keys(),
        **address_space,
    ).lower()
    if address_space:
        (bundle / "backing_bytes.txt").write_text(
            str(address_space["backing_bytes"]) + "\n"
        )
    (core / "source.py").write_text(source)
    (core / "expected.bin").write_bytes(expected_logits.astype("<f4").tobytes())
    (bundle / "runtime.txt").write_text(
        "scope reduced_40_layer_mixed_diagnostic\nmax_cycles 120000000\ntick_limit 4800000001\nabsolute_tolerance 0.00002\nrelative_tolerance 0.00002\n"
    )
    np.savez(bundle / "oracle.npz", **oracle)
    decision = {
        "precision": "mixed diagnostic",
        "swa_precision": (
            "packed FP8 + E8M0 per32" if a.packed_swa else "FP32 diagnostic"
        ),
        "moe_precision": (
            "FP4 packed routed / FP8 shared; FP8 activations; BF16 expert outputs"
            if a.quantized_moe
            else "FP32 diagnostic"
        ),
        "model_acceptance": False,
        "mhc_post_semantics": "official-input-axis-reduction-v1",
        "seed": a.seed,
        "layer": "all40",
        "batch_size": 1,
        "intra_card_tp": getattr(a, "tensor_parallel", 1),
        "sram_placement": getattr(a, "sram_placement", "assigned-core"),
        "routed_expert_count": getattr(a, "experts", 16),
        "context_len": a.context_len,
        "decode_steps": a.steps,
        "initial_token": getattr(a, "initial_token", 5),
        "oracle_tokens": token_records,
        "mode": "functional_decision_replay_with_device_token_feedback",
        "layers": layer_records,
        "device_decision_checks": checks,
        "not_yet_covered": [
            "checkpoint precision",
            "B8 concurrent owners",
            "full-shape",
            "checkpoint prefill",
        ],
        "initial_state": "synthetic nonzero per-layer activations; source compressor/index prefill; SWA imported synthetic state",
    }
    (bundle / "decision.json").write_text(json.dumps(decision, indent=2) + "\n")
    (bundle / "hashes.json").write_text(
        json.dumps(
            {
                str(f.relative_to(bundle)): file_digest(f)
                for f in sorted(bundle.rglob("*"))
                if f.is_file()
            },
            indent=2,
        )
    )
    validate(bundle)
    partition(bundle, a.output / "bundle", a.ssm)
    return decision


def verify_execution(output, prefix="execution"):
    summary = json.loads((output / f"{prefix}.summary.json").read_text())
    decision = json.loads((output / "bundle/decision.json").read_text())
    expected_producers = {
        int(line.split()[0])
        for line in (output / "bundle/decision_checks.tsv").read_text().splitlines()
    }
    observed_producers = set()
    with (output / f"{prefix}.events.jsonl").open() as events:
        for line in events:
            if '"decision_verified"' in line:
                observed_producers.add(json.loads(line)["op_index"])
    decisions_complete = observed_producers == expected_producers
    checks = {}
    with np.load(output / "bundle/oracle.npz") as expected:
        for name in expected.files:
            path = output / f"{prefix}.core0.tensor_{name}.bin"
            wanted = expected[name]
            if name.endswith(("cache_packed_updated", "cache_scales_updated")):
                # An in-place cache allocation contains its latest version at
                # drain. Earlier byte versions were checked by the coupled
                # engine at producer completion, before subsequent overwrites.
                checks[name] = {
                    "pass": decisions_complete,
                    "exact": True,
                    "basis": "native producer-completion byte comparison",
                }
                continue
            exact = wanted.dtype.kind in "iu" or name.endswith("_ranks")
            actual = (
                np.fromfile(path, dtype=wanted.dtype) if path.exists() else np.array([])
            )
            equal = actual.size == wanted.size
            error = None
            if equal:
                actual = actual.reshape(wanted.shape)
                equal = bool(
                    np.array_equal(actual, wanted)
                    if exact
                    else np.allclose(actual, wanted, atol=2e-5, rtol=2e-5)
                )
                error = float(
                    np.max(
                        np.abs(actual.astype(np.float64) - wanted.astype(np.float64))
                    )
                )
            checks[name] = {"pass": equal, "exact": exact, "max_absolute_error": error}
    topology = len(decision["layers"]) == 40 * decision["decode_steps"] * decision[
        "batch_size"
    ] and all(
        {
            r["layer"]
            for r in decision["layers"]
            if r["step"] == step and r.get("request_id", 0) == request
        }
        == set(range(40))
        for request in range(decision["batch_size"])
        for step in range(decision["decode_steps"])
    )
    passed = bool(
        topology
        and decisions_complete
        and all(c["pass"] for c in checks.values())
        and summary["numeric_equal"]
        and summary["drained"]
        and summary["stop_code"] == 0
    )
    result = {
        "pass": passed,
        "scope": "40-layer integration diagnostic",
        "full_model_acceptance": False,
        "layers_per_step": 40,
        "batch_size": decision["batch_size"],
        "device_decisions_verified": len(observed_producers),
        "decode_steps": decision["decode_steps"],
        "checks": checks,
        "oracle_tokens": decision["oracle_tokens"],
        "absolute_tolerance": 2e-5,
        "relative_tolerance": 2e-5,
        "exact_decisions": "integer token/hash and every rank; checked again at actual producer completion",
    }
    (output / "validation.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ssm", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int, default=1017)
    p.add_argument("--context-len", type=int, default=127)
    p.add_argument("--steps", type=int, choices=(1, 3), default=1)
    p.add_argument("--export-only", action="store_true")
    p.add_argument("--packed-swa", action="store_true")
    p.add_argument("--tensor-parallel", type=int, choices=(1, 2), default=1)
    p.add_argument(
        "--sram-placement",
        choices=("assigned-core", "card-pool"),
        default="assigned-core",
    )
    p.add_argument("--binary", type=Path)
    p.add_argument("--experts", type=int, choices=(16, 384), default=16)
    p.add_argument(
        "--quantized-moe",
        action="store_true",
        help="execute packed FP4 routed / FP8 shared experts with FP8 activations",
    )
    p.add_argument("--stage", choices=("all", "verify"), default="all")
    p.add_argument("--prefix", default="execution")
    a = p.parse_args()
    if a.stage == "verify":
        report = verify_execution(a.output, a.prefix)
        print(json.dumps(report, indent=2))
        if not report["pass"]:
            raise SystemExit(1)
        return
    decision = export_bundle(a)
    print(
        json.dumps(
            {
                "exported": True,
                "layers": len(decision["layers"]),
                "oracle_tokens": decision["oracle_tokens"],
            },
            indent=2,
        ),
        flush=True,
    )
    if a.export_only:
        return
    cmd = [
        str(a.binary or a.ssm / "bin/wse_ssm_probe"),
        str(a.output / "bundle"),
        str(a.output / "execution"),
        "660",
        "4",
        str(8 * a.tensor_parallel),
    ]
    with (a.output / "run.log").open("w") as log:
        r = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
    report = (
        verify_execution(a.output)
        if r.returncode == 0
        else {
            "pass": False,
            "scope": "40-layer integration diagnostic",
            "full_model_acceptance": False,
            "returncode": r.returncode,
        }
    )
    report["argv"] = cmd
    (a.output / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if not report["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
