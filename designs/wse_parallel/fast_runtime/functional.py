"""Reduced checkpoint-structure decode and independent layer-oracle validation.

The NumPy provider executes all arithmetic before timing replay. Requests share
one set of deterministic weights and carry separate, mutable histories. The
reference uses the existing (SSM-tested) numerical layer and AttentionState.
Quantization codecs and input initialization are shared with the reference.
"""

import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys
import time

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "tests"))
# ruff: noqa: E402
from attention_pipeline import inputs, rms
from decode_reference import AttentionState, EngramState, bf, mm
from layer_pipeline import export as reference_layer
from moe_pipeline import moe_inputs
from mx_quant_pipeline import reference as mx
from packed_kv_pipeline import reference as kv_pack
from quant_pipeline import oracle as cast
from source_layer_pipeline import rope


def mixes(x, fn, bias, gain):
    flat = x.astype("d").reshape(1, 128)
    u = flat @ fn / np.sqrt(np.mean(flat**2) + 1e-20)
    pre, post, m = np.split(u * np.repeat(gain, [4, 4, 16]) + bias, [4, 8], axis=1)
    m = m.reshape(4, 4)
    m = np.exp(m - m.max(axis=1, keepdims=True))
    m = m / m.sum(axis=1, keepdims=True) + 1e-6
    for i in range(20):
        if i:
            m /= m.sum(axis=1, keepdims=True) + 1e-6
        m /= m.sum(axis=0, keepdims=True) + 1e-6
    return tuple(
        z.astype("f")
        for z in (1 / (1 + np.exp(-pre)) + 1e-6, 2 / (1 + np.exp(-post)), m)
    )


def expand(y, residual, post, comb):
    # FP32 accumulation in input-stream order, as specified by hc_post.
    result = np.zeros_like(residual)
    for j in range(4):
        result += residual[j] * comb[j, :, None]
    return result + y * post.T


def attention_step(state, layer, pos, x):
    d = state.layers[layer]
    rot = rope(pos) if layer >= 2 else inputs(state.seed + layer * 101, pos)["rope"]
    inverse = rot.T
    x = rms(x, d["gamma"])
    q = rms(mm(x, d["wqa"]), d["qgamma"])
    heads = mm(mm(q, d["wqb"]).reshape(2, 32), rot)
    row, packed, scale = mx(mm(rms(mm(x, d["wkv"]), d["kvgamma"]), rot), "FP8E4M3FN")
    slot = pos % 128
    d["cache"][slot] = row[0]
    d["cache_packed"] = (
        d["cache_packed"][: 32 * slot] + packed + d["cache_packed"][32 * (slot + 1) :]
    )
    d["cache_scales"] = d["cache_scales"][:slot] + scale + d["cache_scales"][slot + 1 :]
    cache = d["cache"]
    source = max((i for i in state.sources if i <= layer), default=None)
    if source is not None:
        s = state.sources[source]
        if layer == source:
            projected = mm(bf(x), d["compressor_wkv"])
            if s["ratio"] == 2:
                d["compressor_kv_state"][pos % 2] = projected[0]
                d["compressor_score_state"][pos % 2] = mm(bf(x), d["compressor_wgate"])[
                    0
                ]
            if (pos + 1) % s["ratio"] == 0:
                if s["ratio"] == 2:
                    scores = d["compressor_score_state"].astype("d")
                    w = np.exp(scores - scores.max(axis=0))
                    projected = np.sum(
                        (w / w.sum(axis=0)) * d["compressor_kv_state"],
                        axis=0,
                        keepdims=True,
                    ).astype("f")
                latent = bf(rms(bf(projected), d["compressor_gamma"]))
                key = bf(rms(bf(mm(latent, d["index_wk"])), d["index_gamma"]))
                rotation = rope(pos + 1 - s["ratio"])
                for prefix, values in (
                    ("kv", kv_pack(mm(latent, rotation))),
                    ("key", mx(mm(key, rotation), "FP4")),
                ):
                    row, pack, scale = values
                    s["kv" if prefix == "kv" else "keys"].append(row)
                    s[prefix + "_packed"].append(pack)
                    s[prefix + "_scales"].append(scale)
        if layer in (2, 8, 14, 20, 24, 28, 32, 36):
            queries = mx(mm(bf(mm(q, d["index_wq"])).reshape(2, 32), rot), "FP4")[0]
            dots = bf(mm(queries, np.concatenate(s["keys"]).T))
            weights = bf(bf(mm(x, d["index_weights_proj"])) * np.float32(0.125))
            terms = bf(np.maximum(dots, 0) * weights.T)
            score = bf(terms[:1] + terms[1:])
            state.selected = sorted(np.argsort(-score[0], kind="stable")[:8].tolist())
        cache = np.concatenate([cache, np.concatenate(s["kv"])[state.selected]])
    score = mm(heads, cache.T) * np.float32(32**-0.5)
    peak = score.max(axis=1, keepdims=True)
    ex = np.exp((score - peak).astype("d")).astype("f")
    sink = np.stack([d["sink0"].ravel(), d["sink1"].ravel()])
    prob = (
        ex / (ex.sum(1, keepdims=True, dtype="d") + np.exp((sink - peak).astype("d")))
    ).astype("f")
    out = mm(mm(prob, cache), inverse)
    return mm(
        np.concatenate([mm(out[i : i + 1], d[f"woa{i}"]) for i in range(2)], axis=1),
        d["wob"],
    )


def weights(seed):
    md = moe_inputs(seed + 2, np.ones((1, 32), dtype="f"), 16)
    for e in ["shared"] + [f"expert{i}" for i in range(16)]:
        for w in ("w1", "w2", "w3"):
            k = e + "_" + w
            m = md[k].T.copy()
            if e == "shared":
                scale = np.float32(
                    2 ** np.ceil(np.log2(np.maximum(abs(m).max(), 1e-4) / 448))
                )
                m = cast(m / scale, "FP8E4M3FN") * scale
            else:
                m = mx(m, "FP4")[0]
            md[k] = m.T.copy()
    rng = np.random.default_rng(seed + 1)
    rng.integers(-7, 8, (4, 32))  # original diagnostic initial residual, later replaced
    for p in ("hc_attn", "hc_ffn"):
        md[p + "_fn"] = rng.integers(-7, 8, (128, 24)).astype("f") / 32
        md[p + "_base"] = rng.integers(-7, 8, (1, 24)).astype("f") / 32
    return md


def feedforward(x, d):
    x = bf(x)
    z = x.astype("d") @ d["router"]
    scores = np.sqrt(np.logaddexp(0, z))[0]
    ids = np.argsort(-(scores + d["router_bias"][0]), kind="stable")[:6]
    weights = (1.5 * scores[ids] / (scores[ids].sum() + 1e-20)).astype("f")

    def linear(x, k):
        return bf(mm(mx(x, "FP8E4M3FN")[0], d[k]))

    def expert(e, weight):
        gate = np.minimum(linear(x, e + "_w1"), 10).astype("d")
        up = np.clip(linear(x, e + "_w3"), -10, 10)
        act = (gate * up / (1 + np.exp(-gate))).astype("f")
        return linear(bf(act * weight), e + "_w2")

    out = np.zeros_like(x)
    # Explicit EP8 dispatch, one contribution per selected expert; deterministic combine.
    packets = [[] for _ in range(8)]
    for e, w in zip(ids, weights, strict=True):
        packets[e % 8].append((int(e), w))
    returned = {e: expert(f"expert{e}", w) for card in packets for e, w in card}
    for e in sorted(returned):
        out += returned[e]
    return bf(out + expert("shared", np.float32(1))), ids.tolist(), weights.tolist()


def hash_rows(eg, past):
    rows = []
    offsets = 0
    for n, heads in enumerate(eg.primes, 2):
        h = 0
        for j in range(n):
            h ^= int(eg.multipliers[0, j]) * past[j]
        for p in heads:
            rows.append(offsets + h % p)
            offsets += p
    return rows


def engram(x, eg, past):
    rows = hash_rows(eg, past)
    x = bf(x)
    a = mx(eg.table[rows].reshape(1, -1), "FP8E4M3FN")[0]
    kv = bf(mm(a, eg.weight.T))
    k = kv[:, :128].reshape(4, 32)
    scale = (
        1
        / np.sqrt(np.mean(x * x, axis=1, keepdims=True, dtype="d").astype("f") + 1e-20)
    ) * (
        1
        / np.sqrt(np.mean(k * k, axis=1, keepdims=True, dtype="d").astype("f") + 1e-20)
    )
    dot = (
        (x * (eg.qw * eg.kw) * k).sum(1, keepdims=True, dtype="d").astype("f")
        * scale
        * np.float32(32**-0.5)
    )
    gate = (
        1
        / (
            1
            + np.exp(-np.copysign(np.sqrt(np.maximum(abs(dot), 1e-6)), dot).astype("d"))
        )
    ).astype("f")
    return bf(x + gate * kv[:, 128:]), rows


def generate(output, batch=8, steps=3, context=127, seed=1017):
    if context != 127 or batch < 1 or batch > 8 or not 1 <= steps <= 3:
        raise ValueError("reduced diagnostic domain: 1..8 requests, S=127, 1..3 steps")
    start = time.perf_counter()
    output.mkdir(exist_ok=True, parents=True)
    init = AttentionState(seed, context, steps, True)
    d = [weights(seed + 101 * layer_id) for layer_id in range(40)]
    egs = {i: EngramState(i, seed) for i in (1, 14)}
    rng = np.random.default_rng(seed)
    embed = bf(rng.integers(-15, 16, (64, 32)).astype("f") / 16)
    head = bf(rng.integers(-15, 16, (32, 64)).astype("f") / 16)
    decisions = {
        "schema_version": "wse-reduced-decision-1",
        "mode": "functional_replay_reduced",
        "batch_size": batch,
        "context_len": context,
        "decode_steps": steps,
        "seed": seed,
        "initial_tokens": list(range(5, 5 + batch)),
        "tokens": [],
        "layers": [],
    }
    stats = {}
    limit = 2e-5

    def check(name, a, b):
        diff = float(np.max(abs(a.astype("d") - b.astype("d"))))
        stats[name] = max(stats.get(name, 0), diff)
        np.testing.assert_allclose(
            a,
            b,
            rtol=limit,
            atol=limit,
            err_msg=f"{name} request {request} step {step} layer {layer}",
        )

    logits_archive = []
    for request, initial in enumerate(decisions["initial_tokens"]):
        state, ref = deepcopy(init), deepcopy(init)
        token = rt = initial
        past = [53, 11, 7, 19]
        chosen = []
        for step in range(steps):
            pos = context + step
            hidden = np.repeat(embed[[token]], 4, axis=0)
            rh = np.repeat(embed[[rt]], 4, axis=0)
            pre = np.array([[1, 0, 0, 0]], dtype="f")
            rp = pre.copy()
            past = [(token * 7) % 64] + past[:3]
            for layer, wd in enumerate(d):
                rows = []
                if layer in egs:
                    hidden, rows = engram(hidden, egs[layer], past)
                    rh, ref_rows = egs[layer].evaluate(rh, past)
                    assert rows == ref_rows
                    check("engram", hidden, rh)
                # Each path advances its own history. Reference inputs use the same seed.
                rd = ref.data(layer, pos)
                if layer < 2:
                    rd.update(
                        {
                            k: v
                            for k, v in inputs(seed + 101 * layer, pos).items()
                            if k in ("rope", "inverse_rope")
                        }
                    )
                _, expected, ids_ref, _ = reference_layer(
                    None,
                    None,
                    pos,
                    seed + 101 * layer,
                    extra_data=rd,
                    reference_fn=lambda data, p, ref=ref, layer=layer: ref.evaluate(
                        layer, data, p
                    ),
                    source_fn=lambda *_: None,
                    initial_hidden=rh,
                    initial_pre=rp,
                    return_case=True,
                    quantized_moe=True,
                    packed_swa=True,
                    expert_count=16,
                )
                g = np.array([[0.25, 0.5, 0.125]], dtype="f")
                ap, post, comb = mixes(hidden, wd["hc_attn_fn"], wd["hc_attn_base"], g)
                a = attention_step(state, layer, pos, mm(pre, hidden))
                check("attention", a, expected["output"])
                h = expand(a, hidden, post, comb)
                pre, post, comb = mixes(h, wd["hc_ffn_fn"], wd["hc_ffn_base"], g)
                y, ids, ws = feedforward(rms(mm(ap, h), np.ones((1, 32), "f")), wd)
                check("moe_combined", y, expected["moe_output"])
                assert ids == ids_ref and len(set(ids)) == 6
                check(
                    "routing_weights", np.array(ws), expected["routing_weights"][0, ids]
                )
                hidden = expand(y, h, post, comb)
                rh, rp = expected["layer_hidden"], expected["hc_ffn_pre"]
                check("hidden", hidden, rh)
                check("pre_mix", pre, rp)
                for k in ("cache_packed", "cache_scales"):
                    assert bytes(state.layers[layer][k]) == bytes(ref.layers[layer][k])
                src = max((i for i in state.sources if i <= layer), default=None)
                if src is None:
                    selected = []
                    valid = 0
                else:
                    valid = (pos + 1) // state.sources[src]["ratio"]
                    assert len(state.sources[src]["kv"]) == valid
                    selected = state.selected.copy()
                    assert selected == ref.selected
                    if layer == src:
                        for k in ("kv_packed", "kv_scales", "key_packed", "key_scales"):
                            assert state.sources[src][k] == ref.sources[src][k]
                decisions["layers"].append(
                    {
                        "request_id": request,
                        "step": step,
                        "layer": layer,
                        "position": pos,
                        "experts": ids,
                        "weights": ws,
                        "selected_kv": selected,
                        "engram_rows": rows,
                        "kv_source": src,
                        "kv_valid": valid,
                        "kv_version": valid,
                        "ring_position": pos % 128,
                    }
                )
            logits = mm(rms(mm(pre, hidden), np.ones((1, 32), "f")), head)
            reference_logits = mm(rms(mm(rp, rh), np.ones((1, 32), "f")), head)
            check("logits", logits, reference_logits)
            token, rt = int(logits.argmax()), int(reference_logits.argmax())
            assert token == rt
            chosen.append(token)
            logits_archive.append(logits)
        decisions["tokens"].append(chosen)
        print(f"request {request} tokens {chosen}", flush=True)
    (output / "decisions.json").write_text(
        json.dumps(decisions, separators=(",", ":")) + "\n"
    )
    np.save(output / "logits.npy", np.stack(logits_archive).reshape(batch, steps, 64))
    report = {
        "passed": True,
        "precision": "mixed diagnostic: reduced FP32 dense, BF16 rounding, FP4 routed/FP8 shared experts, packed FP8 SWA, FP4 long KV/index",
        "batch_size": batch,
        "steps": steps,
        "context": context,
        "seed": seed,
        "layer_observations": len(decisions["layers"]),
        "maximum_absolute_error": stats,
        "rtol": limit,
        "atol": limit,
        "absolute_tolerance_basis": "FP32 dot products up to 258 terms with FP64 accumulation and explicit FP32 boundaries; matches prior independent layer threshold; all discrete decisions and packed state require exact equality",
        "tokens": decisions["tokens"],
        "state_checks": "all 40 SWA byte buffers per request checked each step; four KV/index packed backing and scales checked after every source write; both paths own mutable histories",
        "numeric_reference": "tests/layer_pipeline.py and tests/decode_reference.py, distinct execution code; common input generator, scalar quant codecs, RMS and matmul primitives",
        "precision_scope": "reduced shape synthetic nonzero parameters and initialized history, greedy token selection, all candidate blocks valid; no checkpoint generation-quality claim",
        "decisions_sha256": sha256(
            (output / "decisions.json").read_bytes()
        ).hexdigest(),
        "host_prepare_seconds": time.perf_counter() - start,
    }
    (output / "functional_validation.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    return decisions


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--batch-size", default=8, type=int)
    p.add_argument("--context-len", default=127, type=int)
    p.add_argument("--decode-steps", default=3, type=int)
    p.add_argument("--seed", default=1017, type=int)
    a = p.parse_args()
    generate(a.output, a.batch_size, a.decode_steps, a.context_len, a.seed)
