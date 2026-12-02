"""Independent reduced decode state oracle; no simulated times or device writes.

History initialization currently synthesizes valid per-layer attention states
from deterministic nonzero activations. It is explicitly not checkpoint prefill.
The state is shared at the four KV sources and eight index boundaries.
"""

import numpy as np
from attention_pipeline import inputs, reference as window_reference, rms
from compressor_pipeline import mm, reference_latent
from packed_kv_pipeline import reference as kv_quant
from mx_quant_pipeline import reference as mx_quant
from quant_pipeline import oracle
from quant_pipeline import packed_oracle
from index_pipeline import reference as index_reference
from source_layer_pipeline import rope


def bf(x):
    return oracle(x, "BF16")


class AttentionState:
    def __init__(self, seed=1017, context_len=127, steps=3, packed_swa=False):
        self.seed = seed
        self.context_len = context_len
        self.steps = steps
        self.packed_swa = packed_swa
        self.layers = {}
        self.sources = {}
        self.shared = None
        for layer in range(40):
            d = inputs(seed + layer * 101, context_len)
            if packed_swa:
                d["cache"], d["cache_packed"], d["cache_scales"] = mx_quant(
                    d["cache"], "FP8E4M3FN"
                )
            rng = np.random.default_rng(seed + layer * 101 + 37)

            def values(shape, generator=rng):
                return bf(generator.integers(-31, 32, shape).astype(np.float32) / 64)

            if layer >= 2:
                d.update(
                    rope=rope(context_len), inverse_rope=rope(context_len).T.copy()
                )
            if layer in (2, 8, 14, 20, 24, 28, 32, 36):
                d.update(
                    index_wq=values((32, 64)),
                    index_weights_proj=values((32, 2)),
                    index_rope=rope(context_len),
                )
            if layer in (2, 8, 14, 20):
                ratio = 2 if layer < 20 else 1
                capacity = (context_len + steps) // ratio
                d.update(
                    compressor_wkv=values((32, 32)),
                    compressor_wgate=values((32, 32)),
                    compressor_gamma=np.ones((1, 32), np.float32),
                    index_wk=values((32, 32)),
                    index_gamma=np.ones((1, 32), np.float32),
                    compressed_rope=rope(context_len + 1 - ratio),
                    index_key_rope=rope(context_len + 1 - ratio),
                )
                history = values((context_len, 32))
                projected = mm(history, d["compressor_wkv"])
                scores = mm(history, d["compressor_wgate"])
                kv_state = np.zeros((2, 32), np.float32)
                score_state = kv_state.copy()
                for j in range(max(0, context_len - 2), context_len):
                    kv_state[j % 2] = projected[j]
                    score_state[j % 2] = scores[j]
                d.update(
                    compressor_kv_state=kv_state, compressor_score_state=score_state
                )
                state = {
                    "ratio": ratio,
                    "capacity": capacity,
                    "kv": [],
                    "keys": [],
                    "kv_packed": [],
                    "kv_scales": [],
                    "key_packed": [],
                    "key_scales": [],
                }
                for j in range(context_len // ratio):
                    latent = (
                        reference_latent(
                            projected[j * 2 : j * 2 + 2],
                            scores[j * 2 : j * 2 + 2],
                            d["compressor_gamma"],
                        )
                        if ratio == 2
                        else bf(rms(bf(projected[j : j + 1]), d["compressor_gamma"]))
                    )
                    key = bf(rms(bf(mm(latent, d["index_wk"])), d["index_gamma"]))
                    key, kp, ks = mx_quant(mm(key, rope(j * ratio)), "FP4")
                    kv, vp, vs = kv_quant(mm(latent, rope(j * ratio)))
                    for name, value in (
                        ("kv", kv),
                        ("keys", key),
                        ("kv_packed", vp),
                        ("kv_scales", vs),
                        ("key_packed", kp),
                        ("key_scales", ks),
                    ):
                        state[name].append(value)
                d.update(
                    compressed_cache=b"".join(state["kv_packed"])
                    + bytes((capacity - len(state["kv"])) * 16),
                    compressed_scales=b"".join(state["kv_scales"])
                    + bytes((capacity - len(state["kv"])) * 2),
                    index_cache=b"".join(state["key_packed"])
                    + bytes((capacity - len(state["keys"])) * 16),
                    index_scales=b"".join(state["key_scales"])
                    + bytes(capacity - len(state["keys"])),
                )
                self.sources[layer] = state
            self.layers[layer] = d
        self.last_ranks = None
        self.selected = []
        self.decisions = []

    def data(self, layer, position):
        d = {
            k: (v.copy() if isinstance(v, np.ndarray) else v)
            for k, v in self.layers[layer].items()
        }
        if layer >= 2:
            d.update(rope=rope(position), inverse_rope=rope(position).T.copy())
        if layer in (2, 8, 14, 20, 24, 28, 32, 36):
            d["index_rope"] = rope(position)
        if layer in self.sources:
            ratio = self.sources[layer]["ratio"]
            d.update(
                compressed_rope=rope(position + 1 - ratio),
                index_key_rope=rope(position + 1 - ratio),
            )
        elif layer >= 2:
            # These bytes only initialize an isolated component test. The
            # composed program binds the producer's actual IR state instead.
            source = max(k for k in self.sources if k <= layer)
            for name in (
                "compressed_cache",
                "compressed_scales",
                "index_cache",
                "index_scales",
            ):
                d[name] = self.layers[source][name]
        return d

    def evaluate(self, layer, d, position):
        trace = window_reference(d, position, self.packed_swa)
        self.layers[layer]["cache"] = trace["kv_updated"].copy()
        if self.packed_swa:
            self.layers[layer]["cache_packed"] = trace["cache_packed_updated"].tobytes()
            self.layers[layer]["cache_scales"] = trace["cache_scales_updated"].tobytes()
        if layer < 2:
            return trace
        source = max(k for k in self.sources if k <= layer)
        state = self.sources[source]
        ratio = state["ratio"]
        latent = None
        if layer == source:
            x = bf(trace["normalized"])
            projection = mm(x, d["compressor_wkv"])
            if ratio == 2:
                score = mm(x, d["compressor_wgate"])
                ks = self.layers[layer]["compressor_kv_state"]
                ss = self.layers[layer]["compressor_score_state"]
                ks[position % 2] = projection[0]
                ss[position % 2] = score[0]
                if (position + 1) % 2 == 0:
                    latent = reference_latent(ks, ss, d["compressor_gamma"])
            else:
                latent = bf(rms(bf(projection), d["compressor_gamma"]))
        if layer in (2, 8, 14, 20, 24, 28, 32, 36):
            old_keys = np.concatenate(state["keys"])
            ranks, scores, kp, ks, keys = index_reference(
                d, old_keys, latent, trace["qr"], trace["normalized"]
            )
            if latent is not None:
                state["keys"].append(keys[-1:])
                state["key_packed"].append(kp)
                state["key_scales"].append(ks)
            self.last_ranks = ranks
            self.selected = sorted(
                np.argsort(ranks[:, 0])[: min(8, len(ranks))].tolist()
            )
            trace.update(index_ranks=ranks, index_scores_fp32=scores)
            self.decisions.append(
                {
                    "layer": layer,
                    "position": position,
                    "source": source,
                    "selected": self.selected.copy(),
                }
            )
        if latent is not None:
            row, packed, scale = kv_quant(mm(latent, d["compressed_rope"]))
            state["kv"].append(row)
            state["kv_packed"].append(packed)
            state["kv_scales"].append(scale)
        compressed = np.concatenate(state["kv"])
        assert len(compressed) == (position + 1) // ratio
        combined = np.concatenate([trace["kv_updated"], compressed[self.selected]])
        trace.update(attention_kv=combined, kt=combined.T.copy())
        parts = []
        for h in range(2):
            p = f"h{h}"
            score = mm(trace[p + "rot"], combined.T)
            scaled = score * np.float32(32**-0.5)
            maximum = scaled.max(-1, keepdims=True)
            exp = np.exp((scaled - maximum).astype(np.float64)).astype(np.float32)
            den = exp.astype(np.float64).sum(-1, keepdims=True) + np.exp(
                (d[f"sink{h}"] - maximum).astype(np.float64)
            )
            prob = (exp / den).astype(np.float32)
            weighted = mm(prob, combined)
            unrot = mm(weighted, d["inverse_rope"])
            part = mm(unrot, d[f"woa{h}"])
            trace.update(
                {
                    p + "scores": score,
                    p + "scaled": scaled,
                    p + "prob": prob,
                    p + "weighted": weighted,
                    p + "unrot": unrot,
                    p + "projected": part,
                }
            )
            parts.append(part)
        trace["output"] = mm(np.concatenate(parts, axis=1), d["wob"])
        return trace


class EngramState:
    primes = ((17, 19), (23, 29), (31, 37))

    def __init__(self, layer, seed):
        rng = np.random.default_rng(seed + layer * 157)
        self.total = sum(sum(x) for x in self.primes)
        self.multipliers = (
            2
            * np.random.default_rng(10007 * layer).integers(
                0, (np.iinfo(np.int64).max // 64) // 2, size=(1, 4), dtype=np.int64
            )
            + 1
        )
        table = rng.integers(-15, 16, (self.total, 32)).astype(np.float32) / 4
        ts = rng.integers(124, 129, (self.total, 1), dtype=np.uint8)
        wkv = rng.integers(-7, 8, (160, 192)).astype(np.float32) / 8
        ws = rng.integers(122, 125, (5, 6), dtype=np.uint8)
        self.table = bf(table * np.exp2(ts.astype(np.float32) - 127))
        self.weight = wkv * np.repeat(
            np.repeat(np.exp2(ws.astype(np.float32) - 127), 32, 0), 32, 1
        )
        self.qw = bf(rng.integers(8, 25, (4, 32)).astype(np.float32) / 16)
        self.kw = bf(rng.integers(8, 25, (4, 32)).astype(np.float32) / 16)
        self.data = {
            "multipliers": self.multipliers.astype("<i8").tobytes(),
            "engram_table": packed_oracle(table, "FP8E4M3FN"),
            "engram_table_scales": ts.tobytes(),
            "engram_wkv": packed_oracle(wkv, "FP8E4M3FN"),
            "engram_wkv_scales": ws.tobytes(),
            "engram_q_weight": self.qw,
            "engram_k_weight": self.kw,
        }

    def evaluate(self, hidden, tokens):
        products = np.array(tokens, np.int64).reshape(1, 4) * self.multipliers
        rolling = int(products[0, 0])
        hashes = []
        offset = 0
        for i, heads in enumerate(self.primes, 1):
            rolling ^= int(products[0, i])
            for prime in heads:
                hashes.append(rolling % prime + offset)
                offset += prime
        x = bf(hidden)
        activation = mx_quant(self.table[hashes].reshape(1, 192), "FP8E4M3FN")[0]
        kv = bf(mm(activation, self.weight.T))
        key = kv[:, :128].reshape(4, 32)
        value = kv[:, 128:]
        h2 = np.mean(x * x, axis=1, keepdims=True, dtype=np.float64).astype(np.float32)
        k2 = np.mean(key * key, axis=1, keepdims=True, dtype=np.float64).astype(
            np.float32
        )
        rstd = (
            np.float32(1)
            / np.sqrt(h2 + np.float32(1e-20))
            * (np.float32(1) / np.sqrt(k2 + np.float32(1e-20)))
        )
        dot = (
            np.sum(
                x * (self.qw * self.kw) * key, axis=1, keepdims=True, dtype=np.float64
            ).astype(np.float32)
            * rstd
            * np.float32(32**-0.5)
        )
        signed = np.copysign(np.sqrt(np.maximum(np.abs(dot), np.float32(1e-6))), dot)
        gate = (1 / (1 + np.exp(-signed.astype(np.float64)))).astype(np.float32)
        return bf(x + gate * value), hashes
