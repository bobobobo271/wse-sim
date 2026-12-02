"""Execute the full 5120-wide, six-of-384 text router in native SSM."""

import argparse
import json
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np
from pypto import language as pl

from artifact_io import digest
from moe_graph import append_logit_join, append_router, append_router_panel
from packed_kv_pipeline import GraphLowering, Source
from partition_graph import export


def bf16_exact(values):
    words = values.astype("<f4").view("<u4")
    if np.any(words & 0xFFFF):
        raise ValueError("fixture expects exactly representable BF16 values")
    return (words >> 16).astype("<u2").tobytes()


def partitioned_logits(s, x, weight, shards, data, push_offset=None):
    hidden, experts = weight.shape
    width = experts // shards
    storage = s.param("logits_buffer", (1, experts))
    data[storage] = np.zeros((1, experts), np.float32)
    parts, arrived, copies, fanout, consumers = [], [], [], [], []
    for index in range(shards):
        lane = index + (push_offset or 0)
        prefix = f"projection_tp{lane}_"
        columns = slice(index * width, (index + 1) * width)
        w = s.param(prefix + "weight", (hidden, width), "BF16")
        data[w] = bf16_exact(weight[:, columns])
        activation = x
        if push_offset is not None and lane:
            activation = s.param(prefix + "activation_in", (1, hidden), "BF16")
            data[activation] = bytes(2 * hidden)
            fanout.append(activation)
            consumers.append(prefix + "input_fp32")
        part = append_router_panel(s, activation, w, prefix)
        parts.append(part)
        if push_offset is not None and lane:
            dst = s.param(f"received_panel{index}", (1, width))
            data[dst] = np.zeros((1, width), np.float32)
            arrived.append(dst)
            copies.append(
                {
                    "source": part,
                    "destinations": [dst],
                    "before": ["logits_join0"],
                    "traffic_class": 0,
                }
            )
        else:
            arrived.append(part)
    if fanout:
        copies.insert(
            0,
            {
                "source": x,
                "destinations": fanout,
                "before": consumers,
                "traffic_class": 1,
            },
        )
    # Launch every shard before the owner starts joining their outputs.
    storage = append_logit_join(s, storage, arrived)
    return storage, parts, copies


def case(batch, seed, hidden, shards, push_offset=None):
    rng = np.random.default_rng(seed)
    weight = rng.integers(-7, 8, (hidden, 384)).astype(np.float32) / 256
    bias = rng.integers(-15, 16, (1, 384)).astype(np.float32) / 128
    jitters = np.arange(384, dtype=np.float32).reshape(1, -1) / (1 << 20)
    bias += jitters
    program = Source()
    data, oracle, weights, routes, handoffs, copies = {}, {}, [], [], [], []
    for request in range(batch):
        fragment = Source()
        fragment.param("x", (1, hidden), "FP32" if shards == 1 else "BF16")
        local = {}
        partials = []
        transfers = []
        if shards == 1:
            local["router"] = weight
            output = append_router(fragment, "x", 384)
        else:
            gathered, partials, transfers = partitioned_logits(
                fragment, "x", weight, shards, local, push_offset
            )
            output = append_router(fragment, "x", 384, logits=gathered)
        x = rng.integers(-15, 16, (1, hidden)).astype(np.float32) / 16
        logits = x.astype(np.float64) @ weight.astype(np.float64)
        scores = np.sqrt(np.logaddexp(0, logits))
        selected_by = (scores + bias)[0]
        sorted_ids = np.lexsort((np.arange(384), -selected_by))
        chosen = sorted_ids[:6]
        cutoff = float(selected_by[chosen[-1]] - selected_by[sorted_ids[6]])
        if not cutoff > 2e-5:
            raise ValueError("synthetic fixture needs a separated top-six boundary")
        ranks = np.full((384, 1), 6, np.float32)
        ranks[chosen, 0] = np.arange(6)
        result = np.zeros((1, 384), np.float32)
        selected_scores = scores[0, chosen]
        result[0, chosen] = 1.5 * selected_scores / (selected_scores.sum() + 1e-20)
        names = program.import_fragment(fragment, f"request{request}_")
        for transfer in transfers:
            copies.append(
                {
                    "source": names[transfer["source"]],
                    "destinations": [names[v] for v in transfer["destinations"]],
                    "before": [names[v] for v in transfer["before"]],
                    "traffic_class": transfer["traffic_class"],
                }
            )
        data.update(
            {
                names["x"]: x if shards == 1 else bf16_exact(x),
                names["router_bias"]: bias,
                names["rank_limit"]: np.full((384, 1), 6, np.float32),
                names["zeros_column"]: np.zeros((384, 1), np.float32),
            }
        )
        data.update({names[k]: v for k, v in local.items()})
        oracle[names["router_logits"]] = logits.astype(np.float32)
        for part, value in zip(
            partials,
            np.array_split(logits, shards, axis=1) if partials else [],
            strict=True,
        ):
            oracle[names[part]] = value.astype(np.float32)
        oracle[names["router_ranks"]] = ranks
        oracle[names[output]] = result
        if batch == 8:
            for expert in chosen:
                handoffs.append(
                    (
                        request,
                        int(expert),
                        names[output],
                        result[:, expert : expert + 1].copy(),
                    )
                )
        routes.append(
            {
                "request_id": request,
                "owner_card": request,
                "expert_ids": chosen.tolist(),
                "expert_cards": (chosen % 8).tolist(),
                "margin": cutoff,
            }
        )
        weights.append(names[output])
    # Put each owner's router at the head of its program before inserting
    # peer reads. A peer waiting on request 0 must not block its own router.
    for request, expert, value, expected in handoffs:
        prefix = f"request{request}_expert{expert}"
        pick = program.op(
            prefix + "_route_weight",
            f"pl.view({value}, [1, 1], [0, {expert}])",
            (1, 1),
        )
        received = program.op(
            prefix + "_received_weight", f"pl.add({pick}, 0.0)", (1, 1)
        )
        oracle[received] = expected
    if batch == 1:
        final = weights[0]
    else:
        final = program.param("assembly", (batch, 384))
        data[final] = np.zeros((batch, 384), np.float32)
        for request, value in enumerate(weights):
            final = program.op(
                f"assembly_{request}",
                f"pl.assemble({final}, {value}, [{request}, 0])",
                (batch, 384),
            )
        oracle[final] = np.concatenate([oracle[name] for name in weights], axis=0)
    data.update({k: np.array(v, np.float32) for k, v in program.constants.items()})
    return program.render(final, "FullTextRouter"), data, oracle, final, routes, copies


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ssm", type=Path, required=True)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, choices=(1, 8), default=1)
    parser.add_argument("--hidden", type=int, choices=(256, 1024, 5120), default=5120)
    parser.add_argument("--tp", type=int, choices=(1, 8), default=1)
    parser.add_argument("--seed", type=int, default=1017)
    parser.add_argument("--sram-latency-ticks", type=int, default=660)
    parser.add_argument("--build-only", action="store_true")
    parser.add_argument("--push-router-layer", type=int, choices=range(40))
    args = parser.parse_args()
    if args.sram_latency_ticks <= 0:
        parser.error("SRAM latency must be positive")
    if args.tp > 1 and args.batch_size != 1:
        parser.error("the partitioned router fixture uses one owner card")
    lanes = list(range(args.tp))
    push_offset = None
    if args.push_router_layer is not None:
        if args.tp != 8:
            parser.error("push router requires eight projection lanes")
        first = args.push_router_layer % 17 * 8
        if first:
            lanes = [0, *range(first, first + 8)]
        push_offset = int(first > 0)
    cfg_path = args.model / "inference/config.json"
    cfg = json.loads(cfg_path.read_text())
    if (
        [cfg["dim"], cfg["n_routed_experts"], cfg["n_activated_experts"]]
        != [5120, 384, 6]
        or cfg["score_func"] != "sqrtsoftplus"
        or cfg["route_scale"] != 1.5
        or cfg.get("gate_temp", 1.0) != 1.0
        or not cfg.get("norm_topk_prob", True)
    ):
        raise ValueError("unexpected locked text gate configuration")
    t = perf_counter()
    source, data, oracle, final, routes, copies = case(
        args.batch_size, args.seed, args.hidden, args.tp, push_offset
    )
    origin = args.output / "frontend/bundle"
    core = origin / "core0"
    code = 128 << 20
    backing = 256 << 20
    GraphLowering(
        pl.parse_program(source),
        args.ssm,
        data,
        core,
        code_start=code,
        backing_bytes=backing,
        observations=list(oracle),
    ).lower()
    (core / "source.py").write_text(source)
    (core / "expected.bin").write_bytes(oracle[final].astype("<f4").tobytes())
    (origin / "backing_bytes.txt").write_text(f"{backing}\n")
    (origin / "runtime.txt").write_text(
        "scope full_shape_text_router\nmax_cycles 100000000\ntick_limit 4000000001\n"
        "absolute_tolerance 0.00002\nrelative_tolerance 0.00002\n"
    )
    np.savez(origin / "oracle.npz", **oracle)
    decision = {
        "precision": "mixed diagnostic",
        "model_acceptance": False,
        "values": "deterministic synthetic weights and hidden states",
        "seed": args.seed,
        "batch_size": args.batch_size,
        "native_active_cards": args.batch_size,
        "intra_card_tp": len(lanes),
        "sram_placement": "assigned-core",
        "device_decision_checks": [
            {"tensor": k, "producer": k}
            for k in oracle
            if k.endswith(("_logits", "router_ranks"))
        ],
        "routes": routes,
    }
    if copies:
        decision.update(
            sram_copies=copies,
            physical_core_lanes=lanes,
            push_router_layer=args.push_router_layer,
        )
    (origin / "decision.json").write_text(json.dumps(decision, indent=2) + "\n")
    (origin / "hashes.json").write_text(
        json.dumps(
            {
                str(p.relative_to(origin)): digest(p)
                for p in origin.rglob("*")
                if p.is_file()
            },
            indent=2,
        )
        + "\n"
    )
    bundle = args.output / "bundle"
    export(origin, bundle, args.ssm)
    command = [
        str(args.binary),
        str(bundle),
        str(args.output / "execution"),
        str(args.sram_latency_ticks),
        "1",
        str(args.batch_size * len(lanes)),
        "event",
    ]
    record = {
        "scope": "text router only",
        "shape": [args.batch_size, args.hidden, 384],
        "sram_latency_ticks": args.sram_latency_ticks,
        "model_inference_config_sha256": digest(cfg_path),
        "argv": command,
        "reference": decision,
        "prepare_seconds": perf_counter() - t,
    }
    if not args.build_only:
        t = perf_counter()
        with (args.output / "run.log").open("w") as log:
            status = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
        record.update(returncode=status.returncode, native_seconds=perf_counter() - t)
    (args.output / "validation.json").write_text(json.dumps(record, indent=2) + "\n")
    if record.get("returncode", 0):
        raise SystemExit("native router did not pass; see run.log")


if __name__ == "__main__":
    main()
