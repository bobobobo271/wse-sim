"""Lower checkpoint compute templates and decision-dependent WSE operations."""

from collections import Counter, defaultdict
import hashlib
import json
import math
import platform
import subprocess
from pathlib import Path
import random
import sys

from . import (
    activation_pack,
    index_projection,
    kv_unpack,
    index_pack,
    dense_projection,
    query_norm,
    rope,
    window as window_native,
)
from .model_ir import Templates
from .local_operators import (
    CONTINUOUS_MODEL,
    CONTINUOUS_PREFETCH_BEATS,
    MODEL as LOCAL_CORE_MODEL,
    PROFILES as LOCAL_CORE_PROFILES,
    bucket_primes,
    hash_multipliers,
    hash_rows,
)
from .packed import (
    MODEL as PACKED_EXPERTS,
    LOCAL_PACKED_MODEL,
    LOCAL_PACKED_SHAPES,
    LOCAL_PACKED_ARENA,
    LOCAL_PHASES,
    local_packed_service,
    ENGRAM_MODEL,
    K_TILE,
    SRAM_MODEL as PACKED_SRAM,
    column_runs,
    engram_staging,
    fp4_sram_beats,
    packed_bytes,
    staging_per_core,
    N_TILE,
)
from .attention import (
    MODEL as ONLINE_ATTENTION,
    SRAM_MODEL as ATTENTION_SRAM_MODEL,
    STREAMED_MODEL as STREAMED_ATTENTION_MODEL,
    STREAMED_WIDTHS as STREAMED_ATTENTION_WIDTHS,
    streamed_service as attention_streamed_service,
    local_service as attention_local_service,
    phases as attention_phases,
    profile_supported as attention_profile_supported,
    tail_cube_cycles,
)
from .bf16_cast import CAST_MODEL, SINGLE_WRITE, SSM_REFERENCE, cast_beats
from .router_core import (
    ROUTER_CORE_MODEL,
    SSM_LOCAL,
    beat_bytes,
    local_cast_beats,
    local_panel_beats,
    owner_local_beats,
)
from .router_panel import PANEL_MODEL, panel_beats
from .router_rank import OWNER_SCRATCH_BYTES, ROUTER_OWNER_MODEL, owner_beats
from .costs import DEFAULT, SSM_MODEL
from .fabric import (
    COLLECTIVE_SOURCE_MODEL,
    ENGRAM_EJECTION_MODEL,
    EP_SOURCE_MODEL,
    HBM_RETURN_MODEL,
)
from .return_wave import ROUTER_RETURN_MODEL
from .swiglu import LANES as SWIGLU_LANES, SWIGLU_MODEL
from . import (
    compressor_native as compressor,
    engram_gate,
    engram_panel,
    engram_unpack,
    index_native,
    lm_head,
    mhc_streams,
    moe_combine,
    token_selection as greedy,
)
from .wse_parameters import SRAM_FIRST_TICKS, ledger
from .tp import (
    ROUTER_CORES,
    ROUTER_MODEL,
    WEIGHTS,
    cyclic_runs,
    resident_layout,
    router_first_core,
    router_staging,
    tensor_id,
)


def write(path, data):
    path.write_text(json.dumps(data, separators=(",", ":"), allow_nan=False) + "\n")


def synthetic(args, cfg, engram_primes=None):
    generator = random.Random(args.seed)
    initial = [generator.randrange(cfg["vocab_size"]) for _ in range(args.batch_size)]
    tokens = [[] for _ in initial]
    records = []
    if engram_primes:
        vocab = cfg["engram_compressed_vocab_size"]
        lookbacks = cfg["engram_max_ngram_size"]
        pad = cfg["engram_pad_id"] % vocab
        history = []
        for r in range(args.batch_size):
            state_rng = random.Random(f"wse-synthetic-engram-1/{args.seed}/{r}")
            valid = min(args.context_len, lookbacks - 1)
            history.append(
                [state_rng.randrange(vocab) for _ in range(valid)]
                + [pad] * (lookbacks - 1 - valid)
            )
        multipliers = {
            layer: hash_multipliers(layer, lookbacks, vocab) for layer in engram_primes
        }

    for s in range(args.decode_steps):
        for r in range(args.batch_size):
            pos = args.context_len + s
            token = tokens[r][-1] if s else initial[r]
            rng = random.Random(f"wse-synthetic-1/{args.seed}/{r}/{pos}/{token}")
            selected = []
            if engram_primes:
                compressed_tokens = [token % vocab, *history[r]]
                history[r] = compressed_tokens[:-1]
            for layer in range(40):
                ratio = cfg["compress_ratios"][layer]
                valid = (pos + 1) // ratio if ratio else 0
                if layer in cfg["index_source_layers"]:
                    if layer == 20:
                        blocks = sorted(
                            rng.sample(
                                range(max(0, math.ceil(valid / 8) - 1)),
                                min(2047, max(0, math.ceil(valid / 8) - 1)),
                            )
                        )
                        if valid:
                            blocks.append(math.ceil(valid / 8) - 1)
                    if layer > 20 and valid:
                        candidates = [
                            b * 8 + j
                            for b in blocks
                            for j in range(8)
                            if b * 8 + j < valid
                        ]
                    else:
                        candidates = range(valid)
                    selected = sorted(
                        rng.sample(candidates, min(len(candidates), cfg["index_topk"]))
                    )
                pool = (
                    range(0, cfg["n_routed_experts"], 8)
                    if getattr(args, "routing", "uniform") == "hotspot"
                    else range(cfg["n_routed_experts"])
                )
                experts = rng.sample(pool, 6)
                w = [rng.random() + 0.01 for _ in experts]
                if layer in cfg["engram_layer_ids"]:
                    # Preserve the seeded draws for routing and token selection
                    # across revisions of the Engram lookup decision.
                    synthetic_rows = [
                        rng.randrange(
                            cfg["engram_num_embeddings"][
                                cfg["engram_layer_ids"].index(layer)
                            ]
                        )
                        for _ in range(24)
                    ]
                    if engram_primes:
                        synthetic_rows = hash_rows(
                            compressed_tokens, multipliers[layer], engram_primes[layer]
                        )
                else:
                    synthetic_rows = []
                records.append(
                    {
                        "request_id": r,
                        "step": s,
                        "layer": layer,
                        "position": pos,
                        "experts": experts,
                        "weights": [v * 1.5 / sum(w) for v in w],
                        "selected_kv": selected,
                        "kv_valid": valid,
                        "engram_rows": synthetic_rows,
                        **(
                            {
                                "engram_compressed_tokens": compressed_tokens,
                                "engram_multipliers": multipliers[layer],
                            }
                            if engram_primes and layer in engram_primes
                            else {}
                        ),
                        "ring_position": pos % 128,
                    }
                )
            tokens[r].append(rng.randrange(cfg["vocab_size"]))
    return {
        "mode": "synthetic",
        "generator": "wse-synthetic-engram-1" if engram_primes else "wse-synthetic-1",
        "engram_token_compression": (
            "synthetic token modulo compressed vocabulary; initial history seeded separately"
            if engram_primes
            else None
        ),
        "routing": getattr(args, "routing", "uniform"),
        "batch_size": args.batch_size,
        "context_len": args.context_len,
        "decode_steps": args.decode_steps,
        "initial_tokens": initial,
        "tokens": tokens,
        "layers": records,
    }


def export(bundle: Path, args):
    base = Path(__file__).resolve().parents[1]
    # Constants are generated before Templates initializes its frontend imports.
    sys.path.insert(0, str(base / "frontend"))
    deps = Path(args.deps_root)
    hardware = json.loads(Path(args.config).read_text())
    if "memory_plan" not in hardware:
        hw = json.loads(
            (base / "configs/deepseek_v41_flash_1017_wse8.yaml").read_text()
        )
        hardware = {
            **hardware,
            "topology": {**hw["topology"], **hardware.get("topology", {})},
        }
        hw.update(hardware)
        hardware = hw
    if hardware.get("local_packed_service"):
        memory = hardware["memory_plan"]
        memory["per_core_code_bytes"] = max(
            memory["per_core_code_bytes"], hardware["local_packed_code_bytes"]
        )
    if any(
        hardware.get(f"{family}_code_residency")
        for family in ("engram", "dense", "owner")
    ):
        hardware["memory_plan"]["per_core_code_image_bytes"] = hardware["memory_plan"][
            "per_core_code_bytes"
        ]
    if hardware.get("rope_native_service"):
        memory = hardware["memory_plan"]
        hardware["rope_constants"] = {
            "offset": memory["per_core_code_bytes"],
            "bytes_per_core": 2 * args.decode_steps * rope.FREQUENCY_BYTES,
            "storage": "per-core code and read-only constants reservation",
            "path": "rope_constants.bin",
        }
        memory["per_core_code_bytes"] += hardware["rope_constants"]["bytes_per_core"]
        if hardware.get("index_pack_native_service"):
            hardware["source_rope_constants"] = {
                "offset": memory["per_core_code_bytes"],
                "bytes_per_core": args.decode_steps * 256,
                "storage": "per-core code and read-only constants reservation",
                "path": "source_rope_constants.bin",
            }
            memory["per_core_code_bytes"] += args.decode_steps * 256
    if policy := getattr(args, "router_memory_policy", None):
        hardware["router_memory_policy"] = policy
    write(bundle / "hardware.json", hardware)
    sys.path.insert(0, str(base / "tools"))
    from audit_model import audit

    mem = audit(
        deps / "model",
        deps / "model-headers",
        bundle / "hardware.json",
        bundle,
        args.batch_size,
        args.context_len,
        args.decode_steps,
    )
    architecture_revision = json.loads((bundle / "model_sources.json").read_text())[
        "architecture_revision"
    ]
    write(bundle / "wse_parameters.json", ledger(hardware, architecture_revision))
    from .capacity import grid

    write(bundle / "capacity_grid.json", grid(mem, args.decode_steps))
    if not mem["all_static_budgets_fit"]:
        raise ValueError("capacity exceeded: see memory_report.json")
    if args.stage == "capacity":
        from .code_layout import place_images

        for family in ("engram", "dense", "owner"):
            if hardware.get(family + "_code_residency"):
                catalog = json.loads(
                    Path(__file__).with_name(family + "_code_images.json").read_text()
                )
                place_images(mem, family, catalog["images"])
        write(bundle / "memory_report.json", mem)
        write(bundle / "capacity_grid.json", grid(mem, args.decode_steps))
        return
    spec = json.loads((bundle / "model_spec.json").read_text())
    cfg = spec["effective_reference_args"].copy()
    write(
        bundle / "versions.json",
        {
            "python": platform.python_version(),
            "pypto_revision": subprocess.check_output(
                ["git", "-C", str(deps / "pypto"), "rev-parse", "HEAD"], text=True
            ).strip(),
            "wse_revision": subprocess.check_output(
                ["git", "-C", str(base), "rev-parse", "HEAD"], text=True
            ).strip(),
            "model_revision": spec["revision"],
            "architecture": architecture_revision,
            "functional_mode": args.value_mode,
            "compiler": "PyPTO parse_program -> nonempty IR",
            "exporter_sha256": {
                f.name: hashlib.sha256(f.read_bytes()).hexdigest()
                for f in Path(__file__).parent.glob("*.py")
            },
        },
    )
    local_operators = bool(hardware.get("local_mhc_engram_service", False))
    engram_primes = bucket_primes(cfg) if local_operators else {}
    if args.value_mode == "synthetic":
        dec = synthetic(args, cfg, engram_primes)
    else:
        path = getattr(args, "decision_bundle", None)
        if not path:
            raise ValueError(
                "replay requires --decision-bundle containing decisions.json"
            )
        path = Path(path)
        dec = json.loads(
            (path / "decisions.json" if path.is_dir() else path).read_text()
        )
        if dec.get("mode") not in {
            "functional_replay_reduced",
            "functional_replay_full",
        }:
            raise ValueError(
                "replay requires functional decisions with a declared shape"
            )
        if any(
            dec[k] != getattr(args, k)
            for k in ("batch_size", "context_len", "decode_steps")
        ):
            raise ValueError("decision shape differs from requested invocation")
    reduced = dec["mode"] == "functional_replay_reduced"
    if reduced:
        cfg.update(
            dim=32,
            moe_inter_dim=32,
            n_routed_experts=16,
            n_heads=2,
            head_dim=32,
            q_lora_rank=32,
            o_lora_rank=16,
            o_groups=2,
            index_n_heads=2,
            index_head_dim=32,
            index_topk=8,
            vocab_size=64,
            engram_head_dim=32,
            engram_n_heads=2,
            rope_head_dim=8,
        )
    write(bundle / "decisions.json", dec)
    write(
        bundle / "initial_state.json",
        {
            "seed": dec.get("seed", args.seed),
            "token": dec["initial_tokens"],
            "position": args.context_len,
            "owner_card": [r % 8 for r in range(args.batch_size)],
            "swa": {
                "window": 128,
                "valid": min(args.context_len, 128),
                "next_slot": args.context_len % 128,
            },
            "source_state": [
                {
                    "layer": layer,
                    "ratio": cfg["compress_ratios"][layer],
                    "valid": args.context_len // cfg["compress_ratios"][layer],
                    "pending_group_tokens": args.context_len
                    % cfg["compress_ratios"][layer],
                }
                for layer in (2, 8, 14, 20)
            ],
            "contents": (
                "synthetic performance addresses and deterministic decisions only"
                if not reduced
                else "reduced functional prefill state generated by fast_runtime.functional.generate(seed,context); performance uses sealed decisions"
            ),
            "scales": {
                "main_kv": "FP4/16 E4M3",
                "index_key": "FP4/32 E8M0",
                "SWA": "FP8/32 E8M0",
                "weight_expert": "FP4/32 E8M0",
                "weight_dense_fp8": "FP8/(32x32) E8M0",
                "fp4_expert_activation": "FP8/32 E8M0",
            },
        },
    )
    cost_parameters = {
        **DEFAULT,
        "core_model": SSM_MODEL,
        **hardware.get("cost_parameters", {}),
    }
    tp_enabled = hardware.get("resident_tp_readiness", True)
    lm_model = (
        tp_enabled
        and not reduced
        and cfg["dim"] == lm_head.HIDDEN
        and cfg["vocab_size"] == greedy.VOCAB
        and cost_parameters["core_model"] == SSM_MODEL
        and hardware.get("lm_head_native_service", False)
    )
    norm_model = (
        not reduced
        and cfg["dim"] == lm_head.HIDDEN
        and cfg["norm_eps"] == lm_head.NORM_EPS
        and cost_parameters["core_model"] == SSM_MODEL
        and hardware.get("output_norm_native_service", False)
    )
    query_model = (
        not reduced
        and cfg["q_lora_rank"] == query_norm.WIDTH
        and cfg["norm_eps"] == query_norm.EPS
        and cost_parameters["core_model"] == SSM_MODEL
        and hardware.get("query_norm_native_service", False)
    )
    pack_model = (
        query_model
        and hardware.get("activation_pack_native_service", False)
        and (cfg["dim"], cfg["o_groups"] * cfg["o_lora_rank"]) == (5120, 8192)
    )
    rope_model = (
        not reduced
        and hardware.get("rope_native_service", False)
        and hardware.get("online_attention", True)
        and hardware.get("attention_sram_service", False)
        and hardware.get("streamed_attention_service", False)
        and cost_parameters["core_model"] == SSM_MODEL
        and (cfg["n_heads"], cfg["head_dim"], cfg["rope_head_dim"], cfg["o_groups"])
        == (64, 512, 64, 8)
    )
    if rope_model:
        from rope_graph import frequency_table

        (bundle / "rope_constants.bin").write_bytes(
            frequency_table(args.context_len, args.decode_steps, cfg)
        )
    if rope_model and hardware.get("source_rope_constants"):
        from index_pack_graph import source_frequency_table

        (bundle / "source_rope_constants.bin").write_bytes(
            source_frequency_table(args.context_len, args.decode_steps, cfg)
        )
    window_model = (
        rope_model
        and hardware.get("window_native_service", False)
        and cfg["norm_eps"] == 1e-20
        and cfg["window_size"] == 128
        and args.context_len >= 127
    )
    kv_unpack_model = window_model and hardware.get("kv_unpack_native_service", False)
    mhc_native = (
        local_operators
        and not reduced
        and cfg["dim"] == mhc_streams.HIDDEN
        and cfg["norm_eps"] == mhc_streams.NORM_EPS
        and cfg["hc_mult"] == 4
        and cost_parameters["core_model"] == SSM_MODEL
        and hardware.get("mhc_stream_native_service", False)
    )
    token_model = (
        tp_enabled
        and not reduced
        and cfg["vocab_size"] == greedy.VOCAB
        and cost_parameters["core_model"] == SSM_MODEL
        and hardware.get("cyclic_token_selection", False)
    )
    online_attention = (
        hardware.get("online_attention", True)
        and cost_parameters["core_model"] == SSM_MODEL
    )
    attention_sram = online_attention and hardware.get("attention_sram_service", False)
    streamed_attention = attention_sram and hardware.get(
        "streamed_attention_service", False
    )
    packed_experts = (
        hardware.get("packed_experts", True)
        and cost_parameters["core_model"] == SSM_MODEL
    )
    packed_sram = packed_experts and hardware.get("fp4_sram_service", False)
    local_packed = (
        packed_experts and not reduced and hardware.get("local_packed_service", False)
    )
    combine_model = (
        local_packed
        and cfg["dim"] == moe_combine.HIDDEN
        and hardware.get("moe_combine_service", False)
    )
    swiglu_model = (
        packed_experts
        and not reduced
        and cfg["moe_inter_dim"] == 2304
        and hardware.get("swiglu_lane_service", False)
    )
    engram_endpoints = hardware.get("engram_endpoint_transport", True)
    unpack_model = (
        engram_endpoints
        and not reduced
        and hardware.get("engram_unpack_service", False)
        and (
            (cfg["engram_max_ngram_size"] - 1) * cfg["engram_n_heads"],
            cfg["engram_head_dim"],
        )
        == engram_unpack.SHAPE
    )
    bank_merge = engram_endpoints and hardware.get("hbm_return_merge", True)
    packed_engram = (
        engram_endpoints
        and hardware.get("engram_packed_wkv", True)
        and cost_parameters["core_model"] == SSM_MODEL
        and not reduced
    )
    panel_model = (
        packed_engram
        and hardware.get("engram_panel_native_service", False)
        and (cfg["engram_max_ngram_size"] - 1)
        * cfg["engram_n_heads"]
        * cfg["engram_head_dim"]
        == engram_panel.K
    )
    gate_model = (
        packed_engram
        and hardware.get("engram_gate_native_service", False)
        and (cfg["dim"], cfg["hc_mult"], cfg["norm_eps"])
        == (engram_gate.HIDDEN, 4, engram_gate.NORM_EPS)
    )
    compressor_model = (
        not reduced
        and hardware.get("compressor_native_service", False)
        and (cfg["dim"], cfg["head_dim"], cfg["norm_eps"])
        == (compressor.HIDDEN, compressor.WIDTH, compressor.NORM_EPS)
        and tuple(cfg["kv_source_layers"]) == compressor.SOURCE_LAYERS
        and cost_parameters["core_model"] == SSM_MODEL
    )
    index_model = (
        not reduced
        and hardware.get("index_native_service", False)
        and cost_parameters["core_model"] == SSM_MODEL
        and (
            cfg["index_n_heads"],
            cfg["index_head_dim"],
            cfg["candidate_block_size"],
            cfg["index_topk"],
            cfg["candidate_topk_blocks"],
        )
        == (
            index_native.HEADS,
            index_native.DIM,
            index_native.BLOCK,
            index_native.TOPK,
            index_native.CANDIDATE_BUDGET,
        )
    )
    projection_model = (
        index_model
        and tp_enabled
        and compressor_model
        and hardware.get("index_projection_native_service", False)
        and (cfg["head_dim"], cfg["dim"]) == (512, 5120)
    )
    resident = {}
    index_pack_model = (
        window_model
        and projection_model
        and hardware.get("index_pack_native_service", False)
    )
    dense_model = index_pack_model and hardware.get(
        "dense_projection_native_service", False
    )
    dense_outputs = []
    engram_storage = {}
    router_tp = hardware.get("resident_router_tp", False) and not reduced
    router_cast = (
        router_tp
        and hardware.get("router_cast_service", False)
        and cost_parameters["core_model"] == SSM_MODEL
    )
    router_panel = router_cast and hardware.get("router_panel_service", False)
    router_owner = router_panel and hardware.get("router_owner_service", False)
    router_memory = hardware.get("router_memory_policy", SINGLE_WRITE)
    if router_memory not in (SINGLE_WRITE, SSM_REFERENCE, SSM_LOCAL):
        raise ValueError("unknown router memory policy")
    reference_sram = router_memory == SSM_REFERENCE
    local_router = router_owner and router_memory == SSM_LOCAL
    if (
        reference_sram or router_memory == SSM_LOCAL and router_tp
    ) and not router_owner:
        raise ValueError("ssm-reference needs the full resident router service models")
    if (
        tp_enabled
        or engram_endpoints
        or router_tp
        or norm_model
        or query_model
        or mhc_native
        or compressor_model
    ):
        ids = (
            {tensor_id(name, layer_id) for name in WEIGHTS for layer_id in range(40)}
            if tp_enabled
            else set()
        )
        if router_tp:
            ids.update(
                f"layers.{layer}.ffn.gate.{part}"
                for layer in range(40)
                for part in ("weight", "bias")
            )
        engram_ids = {
            f"layers.{layer}.engram.embed.{part}"
            for layer in cfg["engram_layer_ids"]
            for part in ("weight", "scale")
        }
        if packed_engram:
            engram_ids.update(
                f"layers.{layer}.engram.wkv.{part}"
                for layer in cfg["engram_layer_ids"]
                for part in ("weight", "scale")
            )
        if gate_model:
            ids.update(
                f"layers.{layer}.engram.{part}_weight"
                for layer in cfg["engram_layer_ids"]
                for part in ("q", "k")
            )
        if compressor_model:
            ids.update(
                f"layers.{source}.attn.compressor.norm.weight"
                for source in compressor.SOURCE_LAYERS
            )
            ids.update(
                tensor_id("compressor.projection", source)
                for source in compressor.SOURCE_LAYERS
            )
            ids.update(
                tensor_id("compressor.gate", source)
                for source in compressor.RATIO_TWO_LAYERS
            )
        if query_model:
            ids.update(f"layers.{i}.attn.q_norm.weight" for i in range(40))
        if window_model:
            ids.update(f"layers.{i}.attn.kv_norm.weight" for i in range(40))
        if index_pack_model:
            ids.update(
                f"layers.{i}.attn.indexer.k_norm.weight"
                for i in compressor.SOURCE_LAYERS
            )
        if dense_model:
            ids.update(
                dense_projection.tensor_id(name, layer, part)
                for name in dense_projection.ROLES
                for layer in range(40)
                for part in ("weight", "scale")
            )
        if norm_model:
            ids.add("norm.weight")
        if mhc_native:
            ids.update(
                f"layers.{layer}.{branch}_norm.weight"
                for layer in range(40)
                for branch in ("attn", "ffn")
            )
            ids.update(
                tensor_id(name, layer)
                for name in ("mhc.attention.coefficients", "mhc.ffn.coefficients")
                for layer in range(40)
            )
        for row in json.loads((bundle / "tensor_placement.json").read_text()):
            name = row["tensor_id"]
            if name in ids:
                resident[name] = row
            elif engram_endpoints and name in engram_ids:
                engram_storage[name] = row
    templates = Templates(bundle / "ir", deps)
    templates.model_composites(cfg["dim"], cfg["n_routed_experts"])
    if lm_model:
        from lm_head_graph import lm_head_source

        templates.store(
            "lm_head_logical", lm_head_source(cfg["dim"], cfg["vocab_size"])[0]
        )
    if local_operators and not reduced:
        from mhc_graph import mix_rms_source

        templates.store(
            "mhc_coefficient_rms", mix_rms_source(4 * cfg["dim"], cfg["norm_eps"])
        )
    ops = []
    endpoints = []
    decisions = {(d["request_id"], d["step"], d["layer"]): d for d in dec["layers"]}
    if (
        len(decisions) != len(dec["layers"])
        or len(decisions) != args.batch_size * args.decode_steps * 40
    ):
        raise ValueError("decision records missing or duplicated")
    h, inter, hd, heads, qr, og, orr, iw, ih = (
        cfg[k]
        for k in (
            "dim",
            "moe_inter_dim",
            "head_dim",
            "n_heads",
            "q_lora_rank",
            "o_groups",
            "o_lora_rank",
            "index_head_dim",
            "index_n_heads",
        )
    )
    main_bytes = hd // 2 + hd // 16
    index_bytes = iw // 2 + iw // 32

    def add(kind, name, deps, card=None, **kw):
        id_ = len(ops)
        ops.append(
            dict(
                id=id_,
                kind=kind,
                name=name,
                deps=list(dict.fromkeys(deps)),
                card=owner if card is None else card,
                core=kw.pop("core", 0),
                cores=kw.pop("cores", 136),
                request=r,
                step=s,
                layer=layer,
                **kw,
            )
        )
        return id_

    def calc(name, dep, n, kind="vector", **kw):
        return add(kind, name, dep, shape=[n], elements=n, **kw)

    def access(name, dep, b, tier="sram", card=None, **kw):
        if tier == "hbm":
            port = kw.setdefault("port", (kw.get("expert_id", r) + layer) % 8)
            router = (
                (owner if card is None else card) * 160
                + (port // 2) * 40
                + 36
                + port % 2
            )
            receiver = (owner if card is None else card) * 160 + (port // 2) * 40
            if name == "kv.append":
                dep = [
                    add(
                        "noc",
                        "hbm.write_data",
                        dep,
                        card,
                        bytes=b,
                        src=receiver,
                        dst=router,
                    )
                ]
            op = add(tier, name, dep, card, bytes=b, **kw)
            if name != "kv.append":
                op = add(
                    "noc",
                    "hbm.read_data",
                    [op],
                    card,
                    bytes=b,
                    src=router,
                    dst=receiver,
                )
            return op
        return add(tier, name, dep, card, bytes=b, **kw)

    def local_core(name, dependencies, opcode, **metadata):
        reads, writes, _, shape, dtype = LOCAL_CORE_PROFILES[opcode]

        def memory(suffix, parents, beats):
            return access(
                name + suffix,
                parents,
                sum(size * (r + w) for size, r, w in beats),
                cores=1,
                segments=1,
                sram_beats=beats,
                sram_traffic_class=opcode,
            )

        incoming = memory(".sram_read", dependencies, reads)
        stage = add(
            "local_core",
            name,
            [incoming],
            shape=shape,
            dtype=dtype,
            layout="contiguous",
            tile=shape,
            native_opcode=opcode,
            cores=1,
            **metadata,
        )
        return memory(".sram_write", [stage], writes)

    def net(name, dep, b, src, dst):
        return add(
            "noc",
            name,
            dep,
            src,
            bytes=b,
            src=160 * src,
            dst=160 * dst,
            src_card=src,
            dst_card=dst,
        )

    def combine_expert_results(shared, returns):
        ordered = [returns[i] for i in sorted(returns)] + [shared]
        buffer = f"moe-combine/{len(ops)}"
        acquire = add(
            "reserve",
            "moe.combine.reserve",
            ordered,
            cores=1,
            bytes=moe_combine.SCRATCH_BYTES,
            buffer_id=buffer,
            reservation_bytes_per_core=moe_combine.SCRATCH_BYTES,
        )
        inputs = [
            access(
                "moe.combine.input_store",
                [producer, acquire],
                moe_combine.TENSOR_BYTES,
                buffer_id=buffer,
                cores=1,
                input_slot=slot,
                input_offset_bytes=slot * moe_combine.TENSOR_BYTES,
            )
            for slot, producer in enumerate(ordered)
        ]

        def memory(suffix, deps, beats):
            return access(
                "moe.combine" + suffix,
                deps,
                beat_bytes(beats),
                cores=1,
                segments=1,
                sram_beats=beats,
                sram_traffic_class="moe_combine",
                buffer_id=buffer,
            )

        read = memory(".sram_read", inputs, moe_combine.READS)
        combine = add(
            "moe_combine",
            "moe.combine",
            [read],
            cores=1,
            shape=[1, h],
            dtype="bf16",
            accumulation_dtype="fp32",
            layout="contiguous",
            local_witness="moe_owner_combine",
        )
        out = memory(".sram_write", [combine], moe_combine.WRITES)
        return add(
            "release",
            "moe.combine.release",
            [out],
            cores=1,
            buffer_id=buffer,
        )

    def engram_lookup(dependency, lookup_rows, columns):
        lookup = (
            local_core(
                "engram.hash",
                [dependency],
                "engram_hash24",
                hash_layer=layer,
                input_shape=[1, 4],
                local_witness=f"engram_hash_layer{layer}",
            )
            if local_operators and not reduced
            else calc("engram.hash", [dependency], len(lookup_rows), "hash", cores=1)
        )
        by_port = defaultdict(list)
        for row in lookup_rows:
            by_port[row % 8, (row // 8) % 8].append(row)
        request_ready = [lookup]
        storage = {}
        if unpack_model:
            slots = {row: slot for slot, row in enumerate(lookup_rows)}
            if len(slots) != engram_unpack.SHAPE[0]:
                raise ValueError("Engram inputs must cover the exact 24-row projection")
            buffer = f"engram-unpack/{len(ops)}"
            storage["buffer_id"] = buffer
            request_ready.append(
                add(
                    "reserve",
                    "engram.unpack.reserve",
                    [lookup],
                    cores=1,
                    bytes=engram_unpack.SCRATCH_BYTES,
                    reservation_bytes_per_core=engram_unpack.SCRATCH_BYTES,
                    **storage,
                )
            )
        width = columns + columns // 32
        received = []
        for (card, port), rows in sorted(by_port.items()):
            router = card * 160 + (port // 2) * 40 + 36 + port % 2
            request = add(
                "noc",
                "engram.request",
                request_ready,
                owner,
                cores=1,
                bytes=8 * len(rows),
                src=owner * 160,
                dst=router,
                row_ids=rows,
            )
            data = []
            for part, name, size in (
                ("weight", "engram.rows", columns),
                ("scale", "engram.scales", columns // 32),
            ):
                tensor = f"layers.{layer}.engram.embed.{part}"
                layout = engram_storage[tensor]
                stride = layout["row_bytes"]
                if stride < size or not all(
                    0 <= row < layout["shape"][0] for row in rows
                ):
                    raise ValueError("Engram row exceeds audited HBM backing")
                base = layout["card_offsets"][card]
                data.append(
                    add(
                        "hbm",
                        name,
                        [request],
                        card,
                        cores=1,
                        port=port,
                        row_ids=rows,
                        segments=len(rows),
                        bytes=size * len(rows),
                        tensor=tensor,
                        row_offsets=[base + row // 8 * stride for row in rows],
                    )
                )
            reply = add(
                "noc",
                "engram.return",
                data,
                card,
                cores=1,
                bytes=width * len(rows),
                src=router,
                dst=owner * 160,
                row_ids=rows,
            )
            received.append(
                access(
                    "engram.packed_write",
                    [reply],
                    width * len(rows),
                    cores=1,
                    **storage,
                    **(
                        {"lookup_slots": [slots[row] for row in rows]}
                        if unpack_model
                        else {}
                    ),
                )
            )
        elements = len(lookup_rows) * columns
        if unpack_model:
            packed = access(
                "engram.packed_read",
                received,
                beat_bytes(engram_unpack.READS),
                cores=1,
                segments=1,
                sram_beats=engram_unpack.READS,
                sram_traffic_class="engram_unpack",
                **storage,
            )
            unpacked = add(
                "engram_unpack",
                "engram.rows_unpack",
                [packed],
                cores=1,
                shape=list(engram_unpack.SHAPE),
                dtype="bf16",
                packed_dtype="fp8e4m3fn",
                scale_dtype="e8m0-u8",
                quant_block=engram_unpack.QUANT_BLOCK,
                layout="contiguous",
                local_witness="engram_fp8_rows",
            )
            written = access(
                "engram.decoded_write",
                [unpacked],
                beat_bytes(engram_unpack.WRITES),
                cores=1,
                segments=1,
                sram_beats=engram_unpack.WRITES,
                sram_traffic_class="engram_unpack",
                **storage,
            )
            decoded = add(
                "release", "engram.unpack.release", [written], cores=1, **storage
            )
        else:
            packed = access(
                "engram.packed_read", received, width * len(lookup_rows), cores=1
            )
            unpacked = calc(
                "engram.rows_unpack", [packed], elements, "dequant", cores=1
            )
            decoded = access("engram.decoded_write", [unpacked], 2 * elements, cores=1)
        return access("engram.decoded_read", [decoded], 2 * elements, cores=1)

    def owner_kernel(
        name, deps, gamma, shape, inputs, profile, kind, witness, output_dtype
    ):
        workspace = profile[3] - (gamma["planned_bytes"] if gamma else 0)
        buffer = f"{kind}/{len(ops)}"
        storage = {"cores": 1, "buffer_id": buffer}
        room = add(
            "reserve",
            name + ".reserve",
            deps,
            bytes=workspace,
            reservation_bytes_per_core=workspace,
            **storage,
        )
        ready = access(name + ".input_store", [room], inputs, **storage)

        def service(suffix, parents, beats):
            return access(
                name + suffix,
                parents,
                beat_bytes(beats),
                segments=1,
                sram_beats=beats,
                sram_traffic_class=kind,
                **storage,
            )

        reader = service(".sram_read", [ready], profile[0])
        if gamma:
            ops[reader].update(
                tensor=gamma["tensor_id"], gamma_offset=gamma["owner_offset"]
            )
        stage = add(
            kind,
            name,
            [reader],
            cores=1,
            shape=shape,
            dtype="bf16",
            output_dtype=output_dtype,
            layout="contiguous",
            local_witness=witness,
        )
        written = service(".sram_write", [stage], profile[1])
        return add("release", name + ".ready", [written], **storage)

    def mhc_phase(name, ready, opcode, lanes, **weights):
        reads, writes, _, _ = mhc_streams.PROFILES[opcode]
        count = lanes["cores"]
        shard = opcode == "mhc-coeff-shard"

        def service(suffix, parents, beats, **metadata):
            return access(
                name + suffix,
                parents,
                beat_bytes(beats) * count,
                segments=count,
                sram_beats=beats,
                sram_traffic_class=opcode,
                **lanes,
                **metadata,
            )

        reader = service(".sram_read", [ready], reads, **weights)
        geometry = (
            {
                "shape": [1, 4 * h, 1],
                "dtype": "fp32",
                "activation_dtype": "bf16",
                "weight_storage_dtype": "fp32",
                "layout": mhc_streams.SHARD_LAYOUT,
                "tile": list(mhc_streams.SHARD_TILE),
                "tile_capacity": [32, 128, 64],
                "tp_columns_per_core": 1,
            }
            if shard
            else {
                "shape": [4, h],
                "dtype": "bf16",
                "layout": mhc_streams.LAYOUT,
                "output_dtype": "fp32" if opcode == "mhc-coeff-rms" else "bf16",
            }
        )
        stage = add(
            "mhc_stream",
            name,
            [reader],
            native_opcode=opcode,
            local_witness=mhc_streams.witness(opcode),
            **lanes,
            **geometry,
        )
        return service(".sram_write", [stage], writes)

    def mhc_reserve(name, deps, opcode, core=0, count=1):
        lanes = {"core": core, "cores": count, "buffer_id": f"mhc/{len(ops)}"}
        bound = mhc_streams.workspace(opcode)
        room = add(
            "reserve",
            name + ".reserve",
            deps,
            reservation_bytes_per_core=bound,
            bytes=count * bound,
            **lanes,
        )
        return room, lanes

    def mhc_owner(name, deps, opcode, branch=None, identity=False):
        room, lanes = mhc_reserve(name, deps, opcode)
        parents = [room]
        size = mhc_streams.RESIDUAL_BYTES
        weights = {}
        if opcode == "mhc-pre":
            gamma = resident[f"layers.{layer}.{branch}_norm.weight"]
            core = gamma["owner_core"]
            weight = access(
                name + ".gamma_read",
                [room],
                mhc_streams.GAMMA_BYTES,
                core=core,
                cores=1,
                tensor=gamma["tensor_id"],
                gamma_offset=gamma["owner_offset"],
            )
            parents.append(
                add(
                    "noc",
                    name + ".gamma_delivery",
                    [weight],
                    bytes=mhc_streams.GAMMA_BYTES,
                    src=owner * 160 + core // 34 * 40 + core % 34,
                    dst=owner * 160,
                    cores=1,
                )
            )
            size += 16 + mhc_streams.GAMMA_BYTES
            weights["tensor"] = gamma["tensor_id"]
        elif opcode == "mhc-post":
            size += h * 2 + 20 * 4
        else:
            size += 24 * 4
        ready = access(
            name + ".input_store", parents, size, identity_pre=identity, **lanes
        )
        written = mhc_phase(name, ready, opcode, lanes, **weights)
        return add("release", name + ".ready", [written], **lanes)

    def mhc_projection(name, residual):
        key, shape = templates.matmul(1, 4 * h, 24)
        layout = resident_layout(
            resident, name, layer, shape, "fp32", cost_parameters["core_model"]
        )
        if layout is None:
            raise ValueError("missing FP32 mHC coefficient placement")
        runs = list(cyclic_runs(24, layout["first_core"]))
        root = owner * 160
        size = mhc_streams.RESIDUAL_BYTES

        def router(core):
            return root + core // 34 * 40 + core % 34

        source = access(name + ".activation_read", [residual], size, cores=1)
        fanout = add(
            "noc",
            name + ".activation_multicast",
            [source],
            bytes=size,
            src=root,
            destinations=[
                router(core)
                for first, count, _ in runs
                for core in range(max(first, 1), first + count)
            ],
            priority="collective",
            cores=1,
        )
        outputs = []
        for first, count, columns in runs:
            if columns != 1:
                raise ValueError("mHC coefficient lanes expect one FP32 output")
            parents = [fanout] if first else [source, fanout]
            stage = name + ".shard"
            room, lanes = mhc_reserve(stage, parents, "mhc-coeff-shard", first, count)
            ready = access(
                name + ".activation_store",
                [room],
                size * count,
                segments=count,
                **lanes,
            )
            written = mhc_phase(
                stage, ready, "mhc-coeff-shard", lanes, tensor=layout["tensor_id"]
            )
            gathers = []
            for core in range(first, first + count):
                result = [written]
                if core:
                    result = [
                        add(
                            "noc",
                            name + ".delivery",
                            result,
                            bytes=4,
                            src=router(core),
                            dst=root,
                            cores=1,
                        )
                    ]
                gathers.append(
                    access(
                        name + ".gather_store",
                        result,
                        4,
                        cores=1,
                        coefficient_index=(core - layout["first_core"]) % 136,
                        source_core=core,
                    )
                )
            outputs.append(add("release", stage + ".ready", gathers, **lanes))
        return add(
            "barrier",
            name,
            outputs,
            shape=shape,
            dtype="fp32",
            ir_key=key,
            tp_tensor=layout["tensor_id"],
            native_mhc_projection=True,
        )

    def vocabulary_head(norm):
        layout = resident["head.weight"]
        size = 4 * h
        root = owner * 160
        src = access("lm_head.activation_read", [norm], size, cores=1, dtype="fp32")
        fanout = add(
            "noc",
            "lm_head.activation_multicast",
            [src],
            bytes=size,
            src=root,
            destinations=[root + core // 34 * 40 + core % 34 for core in range(1, 136)],
            priority="collective",
            cores=1,
        )
        outputs = []
        for first, count, cols in cyclic_runs(cfg["vocab_size"], layout["first_core"]):
            reads, writes, _, _ = lm_head.PROFILES[cols]
            bound = lm_head.workspace(cols)
            buffer = f"lm-head/{len(ops)}"
            lanes = {"core": first, "cores": count, "buffer_id": buffer}
            room = add(
                "reserve",
                "lm_head.shard.reserve",
                [fanout],
                **lanes,
                bytes=bound * count,
                reservation_bytes_per_core=bound,
            )
            ready = access(
                "lm_head.activation_store",
                [room],
                size * count,
                **lanes,
                dtype="fp32",
                segments=count,
            )
            read = access(
                "lm_head.shard.sram_read",
                [ready],
                beat_bytes(reads) * count,
                **lanes,
                segments=count,
                sram_beats=reads,
                sram_traffic_class="lm_head",
                tensor=layout["tensor_id"],
            )
            stage = add(
                "lm_head_project",
                "lm_head.shard",
                [read],
                core=first,
                cores=count,
                per_core_work=True,
                tp_columns_per_core=cols,
                shape=[1, h, cols],
                dtype="fp32",
                weight_storage_dtype="bf16",
                layout=lm_head.WEIGHT_LAYOUT,
                tile=[1, lm_head.K_TILE, lm_head.N_TILE],
                local_witness=f"lm_head_{cols}",
            )
            written = access(
                "lm_head.shard.sram_write",
                [stage],
                beat_bytes(writes) * count,
                **lanes,
                segments=count,
                sram_beats=writes,
                sram_traffic_class="lm_head",
                logical_output_bytes=4 * cols * count,
            )
            outputs.append(
                add(
                    "release",
                    "lm_head.shard.ready",
                    [written],
                    **lanes,
                    tp_columns_per_core_ready=cols,
                )
            )
        return add(
            "barrier",
            "lm_head",
            outputs,
            shape=[1, h, cfg["vocab_size"]],
            dtype="bf16",
            tp_tensor=layout["tensor_id"],
            ir_key="lm_head_logical",
        )

    def resident_phase(name, parents, opcode, lanes, geometry, weights, model, kind):
        reads, writes, _, _ = model.PROFILES[opcode]
        count = lanes["cores"]

        def memory(suffix, deps, beats, **fields):
            return access(
                name + suffix,
                deps,
                count * beat_bytes(beats),
                **lanes,
                segments=count,
                sram_beats=beats,
                sram_traffic_class=kind,
                **fields,
            )

        read = memory(".sram_read", parents, reads, resident_reads=[weights])
        stage = add(
            kind,
            name,
            [read],
            **lanes,
            **geometry,
            dtype="bf16",
            native_opcode=opcode,
            local_witness=model.witness(opcode),
        )
        return memory(".sram_write", [stage], writes)

    def resident_acquire(name, deps, profile, first, count, resident_bytes):
        lanes = {"core": first, "cores": count, "buffer_id": f"{name}/{len(ops)}"}
        bound = profile[3] - resident_bytes
        room = add(
            "reserve",
            name + ".reserve",
            deps,
            **lanes,
            bytes=count * bound,
            reservation_bytes_per_core=bound,
        )
        return room, lanes

    def resident_projection(name, input_ready, dtype):
        role = index_projection.ROLES.get(name)
        model = index_projection if role else compressor
        kind = "index_project" if role else "compressor_core"
        k, n, ktile = index_projection.GEOMETRY[role] if role else (h, hd, 128)
        key, shape = templates.matmul(1, k, n)
        layout = resident_layout(
            resident, name, layer, shape, "bf16", cost_parameters["core_model"]
        )
        if layout is None or layout["local_weight_layout"] != model.PANEL_LAYOUT:
            raise ValueError("compressor needs a resident BF16 K-major shard")
        stage = name + ".shard"
        root = owner * 160
        element_bytes = 4 if dtype == "fp32" else 2
        published = []
        runs = list(cyclic_runs(n, layout["first_core"]))
        if role:
            source = access(name + ".activation_read", [input_ready], 2 * k, cores=1)
            recipients = [
                root + core // 34 * 40 + core % 34
                for lo, count, _ in runs
                for core in range(lo, lo + count)
                if core
            ]
            input_ready = add(
                "noc",
                name + ".multicast",
                [source],
                bytes=2 * k,
                src=root,
                destinations=recipients,
                priority="collective",
                cores=1,
            )
        for first, count, cols in runs:
            opcode = role or f"proj-{cols}-{dtype}"
            size = cols * layout["row_bytes"]
            room, lanes = resident_acquire(
                stage, [input_ready], model.PROFILES[opcode], first, count, size
            )
            input_store = access(
                name + ".activation_store",
                [room],
                2 * k * count,
                segments=count,
                **lanes,
            )
            weight = {
                "tensor": layout["tensor_id"],
                "offsets": layout["core_offsets"][first : first + count],
                "bytes_per_core": size,
            }
            geometry = {
                "shape": [1, k, cols],
                "tile": [1, ktile, 1 if role else 4],
                "layout": model.PANEL_LAYOUT,
                "output_dtype": dtype,
                "tp_columns_per_core": cols,
            }
            written = resident_phase(
                stage, [input_store], opcode, lanes, geometry, weight, model, kind
            )
            rows = []
            for core in range(first, first + count):
                size = element_bytes * cols
                result = access(
                    name + ".result_read", [written], size, core=core, cores=1
                )
                if core:
                    result = add(
                        "noc",
                        name + ".delivery",
                        [result],
                        bytes=size,
                        cores=1,
                        src=root + core // 34 * 40 + core % 34,
                        dst=root,
                    )
                slots = list(range((core - layout["first_core"]) % 136, n, 136))
                rows.append(
                    access(
                        name + ".gather_store",
                        [result],
                        size,
                        cores=1,
                        source_core=core,
                        output_rows=slots,
                        dtype=dtype,
                    )
                )
            published.append(add("release", stage + ".ready", rows, **lanes))
        return add(
            "barrier",
            name,
            published,
            shape=shape,
            dtype="bf16",
            output_dtype=dtype,
            ir_key=key,
            tp_tensor=layout["tensor_id"],
            **(
                {"native_index_projection": True}
                if role
                else {"native_compressor_projection": True}
            ),
        )

    partial_versions = {}
    kv_versions = {}
    window_reads = {}

    def compressor_latent(activation, ratio, position):
        size = compressor.STATE_SLOT_BYTES
        root = owner * 160
        source = access("compressor.hidden_read", [activation], 2 * h, cores=1)
        fanout = add(
            "noc",
            "compressor.hidden_multicast",
            [source],
            bytes=2 * h,
            src=root,
            destinations=[root + core // 34 * 40 + core % 34 for core in range(1, 136)],
            priority="collective",
            cores=1,
        )
        result = resident_projection(
            "compressor.projection", fanout, "fp32" if ratio == 2 else "bf16"
        )
        parents = [result]
        if ratio == 2:
            score = resident_projection("compressor.gate", fanout, "fp32")
            slot = position % 2
            prev = partial_versions.get((r, layer))
            stored = access(
                "compressor.partial",
                [result, score],
                size,
                cores=1,
                version=position + 1,
                state_slot=slot,
                state_offset_bytes=compressor.state_offset(r, layer, slot),
                dtype="fp32",
                state_access="write",
            )
            partial_versions[r, layer] = stored
            if slot == 0:
                return None
            previous_read = access(
                "compressor.partial_read",
                [prev] if prev is not None else [activation],
                size,
                cores=1,
                version=position,
                state_slot=0,
                state_offset_bytes=compressor.state_offset(r, layer, 0),
                dtype="fp32",
                state_access="read",
                initial_state=prev is None,
            )
            current_read = access(
                "compressor.partial_read",
                [stored],
                size,
                cores=1,
                version=position + 1,
                state_slot=1,
                state_offset_bytes=compressor.state_offset(r, layer, 1),
                dtype="fp32",
                state_access="read",
                initial_state=False,
            )
            parents = [previous_read, current_read]

        name = "compressor.pool_norm"
        gamma = resident[f"layers.{layer}.attn.compressor.norm.weight"]
        room, lanes = resident_acquire(
            name,
            parents,
            compressor.PROFILES[f"pool{ratio}"],
            0,
            1,
            compressor.GAMMA_BYTES,
        )
        buffer = access(
            name + ".input_store", [room], 2 * hd if ratio == 1 else 2 * size, **lanes
        )
        written = resident_phase(
            name,
            [buffer],
            f"pool{ratio}",
            lanes,
            {"shape": [ratio, hd], "layout": "contiguous", "output_dtype": "bf16"},
            {
                "tensor": gamma["tensor_id"],
                "offsets": [gamma["owner_offset"]],
                "bytes_per_core": compressor.GAMMA_BYTES,
            },
            compressor,
            "compressor_core",
        )
        return add("release", name + ".ready", [written], **lanes)

    def index_stage(role, deps, width):
        name = index_native.NAMES[role]
        bounds = index_native.PROFILES[role, width]
        reads, writes, _, capacity = bounds
        local = {"cores": 1, "buffer_id": f"index/{len(ops)}"}
        hold = add(
            "reserve",
            name + ".reserve",
            deps,
            **local,
            bytes=capacity,
            reservation_bytes_per_core=capacity,
        )
        size = index_native.input_bytes(role, width)
        inputs = access(name + ".input_store", [hold], size, **local) if size else hold

        def memory(suffix, dep, beats):
            return access(
                name + suffix,
                [dep],
                beat_bytes(beats),
                **local,
                segments=1,
                sram_beats=beats,
                sram_traffic_class="index_core",
            )

        ready = memory(".sram_read", inputs, reads)
        geometry = {
            "dot": {
                "tile": [
                    32,
                    128,
                    1 << (width - 1).bit_length() if width <= 128 else 64,
                ],
                "activation_storage_dtype": "fp4+e8m0",
            },
            "select-all": {
                "k": width,
                "output_index_space": "compressed_cache_positions",
            },
            "candidate": {
                "k": math.ceil(width / index_native.BLOCK),
                "candidate_budget": index_native.CANDIDATE_BUDGET,
                "candidate_block_size": index_native.BLOCK,
            },
        }
        compute = add(
            "index_core",
            name,
            [ready],
            **local,
            valid_positions=width,
            native_opcode=role,
            layout="contiguous",
            shape=index_native.shape(role, width),
            dtype=(
                "fp4" if role == "dot" else "int32" if role == "select-all" else "bf16"
            ),
            output_dtype=index_native.RESULTS[role][1],
            local_witness=index_native.witness(role, width),
            **geometry.get(role, {}),
        )
        done = memory(".sram_write", compute, writes)
        if role == "candidate":
            ops[done]["candidate_state_offset_bytes"] = (
                r // 8 * index_native.CANDIDATE_SLOT_BYTES
            )
            ops[done]["logical_output_bytes"] = 4 * width
        return add("release", name + ".ready", [done], **local)

    def index_inputs_on_owner(weights, scan):
        root = owner * 160
        receiver = ops[scan]["dst"]
        ks = (
            scan
            if receiver == root
            else add(
                "noc",
                "index.keys_to_owner",
                [scan],
                cores=1,
                bytes=ops[scan]["bytes"],
                src=receiver,
                dst=root,
            )
        )
        join = ops[weights]
        if "tp_tensor" not in join or join.get("native_index_projection"):
            return ks, [weights]
        layout = resident[join["tp_tensor"]]
        pieces = []
        for shard_id in join["deps"]:
            shard = ops[shard_id]
            for core in range(shard["core"], shard["core"] + shard["cores"]):
                head = (core - layout["first_core"]) % 136
                data = access(
                    "index.head_weight_read",
                    [weights],
                    2,
                    cores=1,
                    core=core,
                    head_index=head,
                    dtype="bf16",
                )
                if core:
                    data = add(
                        "noc",
                        "index.head_weight_return",
                        [data],
                        bytes=2,
                        src=root + core // 34 * 40 + core % 34,
                        dst=root,
                        cores=1,
                        head_index=head,
                    )
                pieces.append(data)
        return ks, pieces

    def pack_activation(name, dep, k):
        op = name + ".activation_quant"
        amount = activation_pack.storage(k)
        size = k + k // 32
        buffer = f"packed-activation/{len(ops)}"
        space = add(
            "reserve",
            op + ".output_reserve",
            dep,
            bytes=136 * amount,
            reservation_bytes_per_core=amount,
            buffer_id=buffer,
        )
        result = owner_kernel(
            op,
            [space],
            None,
            [1, k],
            2 * k,
            activation_pack.PROFILES[k],
            "activation_pack",
            activation_pack.witness(k),
            "fp8+e8m0",
        )
        (writer,) = ops[result]["deps"]
        ops[writer].update(
            packed_outputs=activation_pack.output_layout(k), output_buffer_id=buffer
        )
        root = owner * 160
        source = access(op + ".publish_read", [result], size, cores=1, buffer_id=buffer)
        arrival = add(
            "noc",
            op + ".multicast",
            [source],
            bytes=size,
            src=root,
            cores=1,
            destinations=[root + c // 34 * 40 + c % 34 for c in range(1, 136)],
            priority="collective",
        )
        stored = access(
            op + ".replica_store",
            [arrival],
            size * 135,
            core=1,
            cores=135,
            segments=135,
            buffer_id=buffer,
        )
        consumed = access(
            op + ".replica_read",
            [stored],
            size * 136,
            cores=136,
            segments=136,
            buffer_id=buffer,
        )
        return consumed, buffer

    def cube(name, dep, m, k, n, dtype="fp8", groups=1, weight=True, card=None):
        if projection_model and name in index_projection.ROLES:
            (input_ready,) = dep
            return resident_projection(name, input_ready, dtype)
        key, shape = templates.matmul(m, k, n)
        if dense_model and name in dense_projection.ROLES:
            _, expected_k, expected_n, expected_dtype, expected_groups = (
                dense_projection.ROLES[name]
            )
            if (m, k, n, dtype, groups, card) != (
                1,
                expected_k,
                expected_n,
                expected_dtype,
                expected_groups,
                None,
            ):
                raise ValueError(
                    "dense projection differs from the certified physical geometry"
                )
            result, buffer = dense_projection.pipeline(
                name,
                dep,
                owner,
                layer,
                resident,
                pack_activation,
                add,
                access,
                ops,
                key,
                dense_projection.PROFILES,
            )
            dense_outputs.append((name, buffer))
            return result
        layout = (
            resident_layout(
                resident, name, layer, shape, dtype, cost_parameters["core_model"]
            )
            if weight and groups == 1 and m <= 32
            else None
        )
        if layout is not None:
            shards = []
            for lo, count, cols in cyclic_runs(n, layout["first_core"]):
                rhs = access(
                    name + ".operand",
                    dep,
                    count * cols * layout["row_bytes"],
                    card=card,
                    tensor=layout["tensor_id"],
                    segments=count,
                    dtype=dtype,
                    core=lo,
                    cores=count,
                )
                shards.append(
                    add(
                        "gemm",
                        name + ".shard",
                        [rhs],
                        card,
                        shape=[m, k, cols],
                        dtype=dtype,
                        core=lo,
                        cores=count,
                        tp_columns_per_core=cols,
                    )
                )
            return add(
                "barrier",
                name,
                shards,
                card,
                shape=shape,
                ir_key=key,
                tp_tensor=layout["tensor_id"],
                dtype=dtype,
            )
        packed_buffer = None
        if weight:
            activation_input = dep
            elems = k * n * groups
            size = {
                "fp4": (elems + 1) // 2 + (elems + 31) // 32,
                "fp8": elems + math.ceil(k / 32) * math.ceil(n / 32) * groups,
                "bf16": elems * 2,
                "fp32": elems * 4,
            }[dtype]
            dep = [
                access(
                    name + ".operand",
                    dep,
                    size,
                    card=card,
                    tensor=name + ".weight",
                    dtype=dtype,
                )
            ]
            if pack_model and name in activation_pack.WIDTHS:
                if (dtype, m, k, groups, card) != (
                    "fp8",
                    1,
                    activation_pack.WIDTHS[name],
                    1,
                    None,
                ):
                    raise ValueError(
                        "activation packing differs from native projection input"
                    )
                ready, packed_buffer = pack_activation(name, activation_input, k)
                dep.append(ready)
            elif dtype in ("fp8", "fp4"):
                dep = [
                    calc(
                        name + ".activation_quant",
                        dep,
                        m * k * groups,
                        "quant",
                        card=card,
                        dtype=dtype,
                    )
                ]
        product = add(
            "gemm",
            name,
            dep,
            card,
            shape=shape,
            dtype=dtype,
            groups=groups,
            ir_key=key,
            tile=[16, 16, 16],
        )

        if packed_buffer:
            add(
                "release",
                name + ".activation_quant.output_release",
                [product],
                buffer_id=packed_buffer,
            )
        if name in {"attention.q_a", "attention.o_a"}:
            return gather_tp(name, product, card, m * n * groups)
        return product

    def attention(inputs, width, nheads, dim):
        lanes = nheads  # one active head per core; the owner feeds only this KV window
        owner_router = owner * 160
        destinations = [owner_router + i // 34 * 40 + i % 34 for i in range(1, lanes)]
        previous = inputs
        profiled = attention_sram and attention_profile_supported(dim, width)
        streamed = (
            streamed_attention and profiled and width in STREAMED_ATTENTION_WIDTHS
        )

        def phase_access(name, deps, beats):
            return access(
                name,
                deps,
                lanes * sum(size * (reads + writes) for size, reads, writes in beats),
                cores=lanes,
                segments=lanes,
                sram_beats=beats,
                sram_traffic_class="attention",
            )

        for phase, offset, shape in attention_phases(1, dim, width):
            name = f"attention.online.{phase}"
            if phase == "kv_cast":
                # Q and all selected KV are ready on entry. The current tile
                # is sent once along the fanout tree; wait for this tile before
                # updating the streaming softmax state.
                size = shape[-1] * dim * 2
                source = access(
                    "attention.kv_tile_source", previous, size, core=0, cores=1
                )
                if lanes > 1:
                    source = add(
                        "noc",
                        "attention.kv_tile_multicast",
                        [source],
                        bytes=size,
                        src=owner_router,
                        destinations=destinations,
                        priority="collective",
                        cores=lanes,
                    )
                    source = access(
                        "attention.kv_tile_receive",
                        [source],
                        size * (lanes - 1),
                        core=1,
                        cores=lanes - 1,
                        segments=lanes - 1,
                    )
                previous = [source]
            metadata = {
                "shape": shape,
                "dtype": "fp32",
                "cores": lanes,
                "attention_phase": phase,
                "attention_offset": offset,
                "attention_length": width,
                "attention_witness": (
                    f"streamed_attention_{width}"
                    if streamed
                    else f"sparse_attention_{width}"
                ),
                "attention_per_core": True,
            }
            if streamed:
                metadata.update(
                    layout="contiguous",
                    head_input_storage={"query": "bf16", "kv": "bf16", "sink": "fp32"},
                    kv_tile_limit=64,
                )
            is_cube = phase in {"scores", "values"}
            if is_cube:
                key, _ = templates.matmul(*shape, dtype="FP32" if streamed else "BF16")
                metadata["ir_key"] = key
                if profiled and tail_cube_cycles(phase, shape):
                    metadata["native_opcode"] = f"attention_tail_{phase}"
            else:
                metadata["native_opcode"] = phase
            if profiled:
                reads, writes, cycles = (
                    attention_streamed_service(phase, offset, width)
                    if streamed
                    else attention_local_service(phase, offset, shape)
                )
                if reads:
                    previous = [phase_access(name + ".sram_read", previous, reads)]
                previous = [
                    add(
                        "attention_control",
                        name + ".control",
                        previous,
                        shape=shape,
                        dtype="fp32",
                        cores=lanes,
                        native_opcode=f"{phase}:{cycles}" if streamed else phase,
                        per_core_work=True,
                        **({"attention_streamed_control": True} if streamed else {}),
                    )
                ]
            previous = [
                add(
                    "gemm" if is_cube else "attention",
                    name,
                    previous,
                    **metadata,
                )
            ]
            if profiled:
                previous = [phase_access(name + ".sram_write", previous, writes)]
        return previous[0]

    def gather_tp(name, producer, card, elements):
        base = (owner if card is None else card) * 160
        roots = [base + d * 40 for d in range(4)]
        transfers = [
            add(
                "noc",
                name + ".tp_allgather",
                [producer],
                card,
                bytes=math.ceil(elements * 2 / 4),
                src=src,
                destinations=[dst for dst in roots if dst != src],
                priority="collective",
            )
            for src in roots
        ]
        return add("barrier", name + ".tp_join", transfers, card)

    def select_token(lm, token):
        placement = resident["head.weight"]
        base = owner * 160

        def reserve(name, parents, width, core, count):
            scratch = greedy.PROFILES[width][3]
            buffer = f"token-select/{len(ops)}"
            hold = add(
                "reserve",
                name + ".reserve",
                parents,
                core=core,
                cores=count,
                buffer_id=buffer,
                bytes=scratch * count,
                reservation_bytes_per_core=scratch,
            )
            return hold, buffer

        def kernel(name, inputs, width, core, count, buffer, witness, output_dtype):
            rd, wr, _, _ = greedy.PROFILES[width]
            lane = {"core": core, "cores": count}

            def memory(suffix, deps, beats):
                return access(
                    name + suffix,
                    deps,
                    beat_bytes(beats) * count,
                    **lane,
                    segments=count,
                    sram_beats=beats,
                    sram_traffic_class="token_selection",
                    buffer_id=buffer,
                )

            ready = memory(".sram_read", inputs, rd)
            computed = add(
                "token_argmax",
                name,
                [ready],
                **lane,
                per_core_work=True,
                shape=[1, width],
                dtype="fp32",
                layout="contiguous",
                output_dtype=output_dtype,
                local_witness=witness,
            )
            return memory(".sram_write", [computed], wr)

        if ops[lm]["kind"] != "barrier" or ops[lm].get("tp_tensor") != "head.weight":
            raise ValueError("cyclic token selection requires resident LM head shards")
        root, root_buffer = reserve("token.select.merge", [lm], greedy.LANES, 0, 1)
        slots = []
        for ident in ops[lm]["deps"]:
            shard = ops[ident]
            width = (
                shard["tp_columns_per_core_ready"]
                if lm_model
                else shard["tp_columns_per_core"]
            )
            first, count = shard["core"], shard["cores"]
            hold, buffer = reserve("token.select.shard", [ident], width, first, count)
            logits = (
                hold
                if lm_model
                else access(
                    "token.select.logits_write",
                    [hold],
                    4 * width * count,
                    core=first,
                    cores=count,
                    segments=count,
                    dtype="fp32",
                    buffer_id=buffer,
                )
            )
            pair = kernel(
                "token.select.shard",
                [logits],
                width,
                first,
                count,
                buffer,
                f"token_shard_{width}",
                "fp32_pair",
            )
            ready = add(
                "release",
                "token.select.shard.release",
                [pair],
                core=first,
                cores=count,
                buffer_id=buffer,
            )
            for core in range(first, first + count):
                fetched = access(
                    "token.select.pair_read",
                    [ready],
                    greedy.PAIR_BYTES,
                    core=core,
                    cores=1,
                )
                if core:
                    fetched = add(
                        "noc",
                        "token.select.pair_send",
                        [fetched],
                        bytes=greedy.PAIR_BYTES,
                        src=base + core // 34 * 40 + core % 34,
                        dst=base,
                        core=core,
                        cores=1,
                    )
                slots.append(
                    access(
                        "token.select.candidate_store",
                        [fetched, root],
                        greedy.PAIR_BYTES,
                        cores=1,
                        segments=2,
                        source_core=core,
                        candidate_slot=core,
                        first_token=(core - placement["first_core"]) % greedy.LANES,
                        buffer_id=root_buffer,
                    )
                )
        written = kernel(
            "token.select.merge",
            slots,
            greedy.LANES,
            0,
            1,
            root_buffer,
            "token_merge",
            "int32",
        )
        return add(
            "release",
            "token.select",
            [written],
            cores=1,
            token=token,
            buffer_id=root_buffer,
        )

    def packed_projection(
        name,
        inputs,
        weights_ready,
        k,
        n,
        dtype,
        card,
        buffer_id,
        resident_weights=None,
    ):
        tag = len(ops)
        completed = []
        for core, count, cols in column_runs(n):
            profiled = packed_sram and dtype == "fp4" and k % K_TILE == 0
            shape = [1, k, cols]
            loc = {"core": core, "cores": count}
            packed = packed_bytes(k, cols, dtype) * count
            decoded = 4 * k * cols * count
            parent = {
                "packed_projection": tag,
                "packed_dtype": dtype,
                "packed_role": name,
                "packed_witness": f"packed_linear_{dtype}",
                "shape": shape,
                **loc,
            }

            def vec(phase, deps, parent=parent):
                return add(
                    "packed",
                    f"{name}.{phase}",
                    deps,
                    card,
                    dtype=dtype,
                    native_opcode=phase,
                    packed_phase=phase,
                    **parent,
                )

            def memory(phase, deps, size, loc=loc, count=count, **metadata):
                return access(
                    f"{name}.{phase}",
                    deps,
                    size,
                    card=card,
                    segments=count,
                    buffer_id=buffer_id,
                    packed_projection=tag,
                    packed_dtype=dtype,
                    packed_role=name,
                    **metadata,
                    **loc,
                )

            def sram_batch(phase, deps, cols=cols, count=count):
                beats = fp4_sram_beats(k, cols, phase)
                size = sum(b * (r + w) for b, r, w in beats)
                return memory(
                    phase + "_sram",
                    deps,
                    size * count,
                    sram_beats=[list(row) for row in beats],
                )

            activation_inputs = inputs[core] if resident_weights else inputs
            if (
                local_packed
                and name.startswith(("expert.", "shared."))
                and (k, cols) in LOCAL_PACKED_SHAPES
            ):
                parent.update(
                    packed_witness=f"packed_shard_{dtype}_{k}_{cols}",
                    packed_local_profile=LOCAL_PACKED_MODEL,
                    packed_lane_allocation_bytes=LOCAL_PACKED_ARENA[dtype],
                    layout="contiguous",
                    tile=[1, K_TILE, N_TILE],
                    activation_storage_dtype="bf16",
                )
                materialized = weights_ready
                if dtype == "fp4":
                    materialized = [memory("packed_write", weights_ready, packed)]
                previous = activation_inputs
                key, _ = templates.matmul(*shape, dtype="FP32")
                for phase in LOCAL_PHASES:
                    before, after, _ = local_packed_service(dtype, k, cols, phase)
                    if phase == "decode" and dtype == "fp4":
                        previous = [*previous, *materialized]
                    for side, beats in (("read", before), ("write", after)):
                        if side == "write":
                            control = add(
                                "packed_control",
                                f"{name}.{phase}.control",
                                previous,
                                card,
                                **parent,
                                native_opcode=phase,
                                dtype=dtype,
                                per_core_work=True,
                            )
                            if phase == "matmul":
                                compute = add(
                                    "gemm",
                                    name + ".matmul",
                                    [control],
                                    card,
                                    dtype="fp32",
                                    native_opcode="packed_panel",
                                    packed_phase=phase,
                                    ir_key=key,
                                    **parent,
                                )
                            else:
                                compute = vec(phase, [control])
                            previous = [compute]
                        if beats:
                            previous = [
                                memory(
                                    f"{phase}.sram_{side}",
                                    previous,
                                    count
                                    * sum(size * (rd + wr) for size, rd, wr in beats),
                                    sram_beats=[list(row) for row in beats],
                                    sram_traffic_class="packed_local",
                                )
                            ]
                completed.append(previous[0])
                continue
            if profiled:
                activation_inputs = [sram_batch("activation", activation_inputs)]
            activation = vec("activation", activation_inputs)
            materialized = weights_ready
            if dtype == "fp4":
                materialized = [memory("packed_write", weights_ready, packed)]
            placement = {}
            if resident_weights:
                placement["resident_reads"] = [
                    {
                        "tensor": layout["tensor_id"],
                        "offsets": layout["core_offsets"][core : core + count],
                        "bytes_per_core": layout["panel_bytes"] * (cols // 32),
                    }
                    for layout in resident_weights
                ]
            weight = memory("operand", materialized, packed, **placement)
            unpack = vec("decode", [weight])
            if profiled:
                store = sram_batch("decode", [unpack])
                ready = sram_batch("matmul", [store, activation])
            else:
                store = memory("decoded_write", [unpack], decoded)
                ready = memory("decoded_read", [store], decoded)
            key, _ = templates.matmul(*shape)
            gemm = add(
                "gemm",
                name + ".matmul",
                [activation, ready],
                card,
                dtype="fp32",
                native_opcode="packed_panel",
                packed_phase="matmul",
                ir_key=key,
                **parent,
            )
            epilogue = vec("epilogue", [gemm])
            completed.append(
                sram_batch("epilogue", [epilogue]) if profiled else epilogue
            )
        return add(
            "barrier",
            name,
            completed,
            card,
            packed_projection=tag,
            packed_role=name,
            packed_dtype=dtype,
            packed_logical_shape=[1, k, n],
        )

    def engram_native_bands(name, inputs, bands, weights, buffer_id, outputs):
        def service(suffix, deps, beats, lanes, **metadata):
            count = lanes["cores"]
            return access(
                name + ".panel" + suffix,
                deps,
                beat_bytes(beats) * count,
                **lanes,
                segments=count,
                sram_beats=beats,
                sram_traffic_class="engram_panel",
                **metadata,
            )

        ready = []
        for first, count, cols in bands:
            lanes = {"core": first, "cores": count, "buffer_id": buffer_id}
            predecessor = inputs[first]
            for index in range(cols // N_TILE):
                opcode = engram_panel.context(index)
                reads, writes, _ = engram_panel.profile(opcode)
                resident_reads = [
                    {
                        "tensor": weight["tensor_id"],
                        "offsets": [
                            offset + index * weight["panel_bytes"]
                            for offset in weight["core_offsets"][first : first + count]
                        ],
                        "bytes_per_core": weight["panel_bytes"],
                    }
                    for weight in weights
                ]
                reader = service(
                    ".sram_read",
                    predecessor,
                    reads,
                    lanes,
                    resident_reads=resident_reads,
                )
                kernel = add(
                    "engram_project_panel",
                    name + ".panel",
                    [reader],
                    **lanes,
                    local_witness=engram_panel.WITNESS,
                    shape=engram_panel.SHAPE,
                    tile=engram_panel.TILE,
                    panel_index=index,
                    native_opcode=opcode,
                    per_core_work=True,
                    dtype="fp8",
                    activation_storage_dtype="bf16",
                    output_dtype="bf16",
                    scale_dtype="e8m0",
                    layout=engram_panel.WEIGHT_LAYOUT,
                )
                predecessor = [
                    service(
                        ".sram_write",
                        [kernel],
                        writes,
                        lanes,
                        panel_output_offset_bytes=index * 2 * engram_panel.N,
                        logical_output_bytes=count * 2 * engram_panel.N,
                    )
                ]
            ready.append(predecessor[0])
        return add(
            "barrier",
            name,
            ready,
            packed_role=name,
            packed_dtype="fp8",
            packed_logical_shape=[1, engram_panel.K, outputs],
            native_engram_bands=True,
            native_engram_context=engram_panel.CONTEXT_MODEL,
        )

    def engram_projection(decoded, rank, outputs):
        name = "engram.wkv"
        buffer = f"engram/{len(ops)}"
        bound = (
            engram_panel.LANE_ARENA_BYTES
            if panel_model
            else engram_staging(rank, outputs)
        )
        reserve = add(
            "reserve",
            name + ".stage_acquire",
            [decoded],
            bytes=136 * bound,
            buffer_id=buffer,
            reservation_bytes_per_core=bound,
        )
        base = owner * 160
        routers = [base + i // 34 * 40 + i % 34 for i in range(136)]
        fanout = add(
            "noc",
            name + ".broadcast",
            [reserve],
            bytes=2 * rank,
            src=base,
            destinations=routers[1:],
            cores=1,
        )
        # Core zero already owns the decoded rows. Other cores write the
        # received copy before it can be read or quantized.
        inputs = {}
        bands = list(column_runs(outputs))
        for first, count, _ in bands:
            write_first = max(1, first)
            copies = first + count - write_first
            ready = [reserve]
            if copies:
                ready.append(
                    access(
                        name + ".input_write",
                        [fanout],
                        2 * rank * copies,
                        core=write_first,
                        cores=copies,
                        segments=copies,
                        buffer_id=buffer,
                    )
                )
            inputs[first] = [
                access(
                    name + ".input_read",
                    ready,
                    2 * rank * count,
                    core=first,
                    cores=count,
                    segments=count,
                    buffer_id=buffer,
                )
            ]
        weights = [
            engram_storage[f"layers.{layer}.engram.wkv.{part}"]
            for part in ("weight", "scale")
        ]
        matrix = (
            engram_native_bands(name, inputs, bands, weights, buffer, outputs)
            if panel_model
            else packed_projection(
                name,
                inputs,
                [reserve],
                rank,
                outputs,
                "fp8",
                owner,
                buffer,
                resident_weights=weights,
            )
        )
        pieces = []
        row_offset = 0
        for (first, count, cols), done in zip(bands, ops[matrix]["deps"], strict=True):
            written = access(
                name + ".output_write",
                [done],
                2 * cols * count,
                core=first,
                cores=count,
                segments=count,
                buffer_id=buffer,
            )
            for core in range(first, first + count):
                source = access(
                    name + ".output_read",
                    [written],
                    2 * cols,
                    core=core,
                    cores=1,
                    buffer_id=buffer,
                )
                if core:
                    source = add(
                        "noc",
                        name + ".gather_rows",
                        [source],
                        bytes=2 * cols,
                        src=routers[core],
                        dst=base,
                        core=core,
                        cores=1,
                        output_row_offset=row_offset,
                    )
                    source = access(
                        name + ".gather_write",
                        [source],
                        2 * cols,
                        cores=1,
                        buffer_id=buffer,
                    )
                pieces.append(source)
                row_offset += cols
        gathered = access(
            name + ".gather_read",
            [matrix, *pieces],
            2 * outputs,
            cores=1,
            buffer_id=buffer,
        )
        return add("release", name + ".stage_release", [gathered], buffer_id=buffer)

    def engram_residual_update(residual, projected):
        name = "engram.normalized_gate"
        lanes = {"buffer_id": f"engram-gate/{len(ops)}", "cores": 1}
        bound = engram_gate.SCRATCH_BYTES + engram_gate.OUTPUT_BYTES
        room = add(
            "reserve",
            name + ".reserve",
            [residual, projected],
            **lanes,
            bytes=bound,
            reservation_bytes_per_core=bound,
        )
        inputs = access(name + ".input_store", [room], engram_gate.INPUT_BYTES, **lanes)
        weights = []
        for part in ("q", "k"):
            weight = resident[f"layers.{layer}.engram.{part}_weight"]
            weights.append(
                {
                    "tensor": weight["tensor_id"],
                    "offset": weight["owner_offset"],
                    "bytes": engram_gate.WEIGHT_BYTES,
                }
            )

        def service(suffix, parent, beats, **metadata):
            return access(
                name + suffix,
                [parent],
                beat_bytes(beats),
                **lanes,
                segments=1,
                sram_beats=beats,
                sram_traffic_class="engram_gate",
                **metadata,
            )

        read = service(".sram_read", inputs, engram_gate.READS, resident_reads=weights)
        kernel = add(
            "engram_gate",
            name,
            [read],
            **lanes,
            shape=engram_gate.SHAPE,
            dtype="bf16",
            layout="contiguous",
            local_witness="engram_normalized_gate",
            weight_storage_dtype="bf16",
            projected_shape=[1, 5 * h],
        )
        output = service(".sram_write", kernel, engram_gate.WRITES)
        return add("release", name + ".ready", [output], **lanes)

    def owner_phase(name, parents, phase, buffer_id, decision_ref=None):
        beats = (
            owner_local_beats(phase, hardware.get("sram_first_ticks", SRAM_FIRST_TICKS))
            if local_router
            else owner_beats(phase, probe_gates=reference_sram)
        )
        service = access(
            name + "_sram",
            parents,
            sum(size * (r + w) for size, r, w in beats),
            cores=1,
            sram_beats=beats,
            sram_traffic_class="router_owner",
            buffer_id=buffer_id,
            **({"router_owner_phase": phase} if local_router else {}),
        )
        extra = {"decision_ref": decision_ref} if decision_ref is not None else {}
        return calc(
            name,
            [service],
            384,
            "router_owner",
            dtype="fp32",
            cores=1,
            native_opcode=f"local:{phase}" if local_router else phase,
            ir_key="resident_router_owner" if local_router else "router",
            **extra,
        )

    def router_projection(activation):
        name = "router"
        width = ROUTER_CORES
        first = router_first_core(layer)
        peers = list(range(max(1, first), first + width))
        experts = cfg["n_routed_experts"]
        cols = experts // width
        buffer = f"router/{len(ops)}"
        bound = router_staging(h, experts, router_panel)
        base_router = owner * 160
        group = {"core": first, "cores": width}
        weight = resident[f"layers.{layer}.ffn.gate.weight"]
        bias = resident[f"layers.{layer}.ffn.gate.bias"]
        reserve = add(
            "reserve",
            name + ".stage_acquire",
            [activation],
            bytes=width * bound,
            buffer_id=buffer,
            reservation_bytes_per_core=bound,
            **group,
        )
        owner_buffer = None
        owner_ready = []
        if router_owner:
            owner_buffer = f"router_owner/{len(ops)}"
            owner_ready = [
                add(
                    "reserve",
                    name + ".owner_acquire",
                    [reserve],
                    cores=1,
                    bytes=OWNER_SCRATCH_BYTES,
                    reservation_bytes_per_core=OWNER_SCRATCH_BYTES,
                    buffer_id=owner_buffer,
                )
            ]
        source = access(name + ".input_source", [reserve], 2 * h, cores=1)
        send = add(
            "noc",
            name + ".input_multicast",
            [source],
            bytes=2 * h,
            cores=1,
            src=base_router,
            destinations=[base_router + c // 34 * 40 + c % 34 for c in peers],
            priority="collective",
        )
        recv = access(
            name + ".input_receive",
            [send],
            2 * h * len(peers),
            core=peers[0],
            cores=len(peers),
            segments=len(peers),
        )
        activation_memory, weight_memory = {}, {}
        if router_cast:
            reads, writes = cast_beats(h)
            weight_reads, weight_writes = cast_beats(
                h * cols, spill_dirty_weight=reference_sram
            )
            if local_router:
                reads, writes = local_cast_beats("activation")
                weight_reads, weight_writes = local_cast_beats("weight")
            activation_memory = {
                "sram_beats": reads,
                "sram_traffic_class": "router_activation",
            }
            weight_memory = {
                "sram_beats": weight_reads,
                "sram_traffic_class": "router_weight",
            }
        a = access(
            name + ".input_read",
            [source, recv],
            width * (beat_bytes(reads) if local_router else 2 * h),
            segments=width,
            **activation_memory,
            **group,
        )
        weight_access = dict(
            segments=width,
            tensor=weight["tensor_id"],
            dtype="bf16",
            **weight_memory,
            **group,
        )
        if not (reference_sram or local_router):
            w = access(
                name + ".weight_bf16",
                [reserve],
                weight["planned_bytes"],
                **weight_access,
            )
        fp32_bytes = 4 * h * (cols + 1) * width
        if router_cast:
            cast_fields = {
                **group,
                "dtype": "fp32",
                "per_core_work": True,
                "ir_key": "resident_router_panel",
                "conversion": "bf16-to-fp32",
            }
            control = calc(
                name + ".activation_transport",
                [a],
                h,
                "bf16_widen_transport",
                **({"native_opcode": "activation"} if local_router else {}),
                **cast_fields,
            )
            converted = calc(
                name + ".activation_fp32", [control], h, "bf16_widen", **cast_fields
            )
            activation_write = access(
                name + ".activation_fp32_write",
                [converted],
                4 * h * width,
                segments=width,
                sram_beats=writes,
                sram_traffic_class="router_activation",
                **group,
            )
            if reference_sram or local_router:
                w = access(
                    name + ".weight_bf16",
                    [activation_write],
                    (
                        width * beat_bytes(weight_reads)
                        if local_router
                        else weight["planned_bytes"]
                    ),
                    **weight_access,
                )
            weight_control = calc(
                name + ".weight_transport",
                [w],
                h * cols,
                "bf16_widen_transport",
                **({"native_opcode": "weight"} if local_router else {}),
                **cast_fields,
            )
            converted = calc(
                name + ".expand_fp32",
                [weight_control],
                h * cols,
                "bf16_widen",
                **cast_fields,
            )
            weight_write = access(
                name + ".fp32_write",
                [converted],
                width * sum(size * (r + w) for size, r, w in weight_writes),
                segments=width,
                sram_beats=weight_writes,
                sram_traffic_class="router_weight",
                **group,
            )
            ready = [activation_write, weight_write]
        else:
            converted = calc(
                name + ".expand_fp32",
                [a, w],
                h * (cols + 1) * width,
                dtype="fp32",
                conversion="bf16-to-fp32",
                ir_key="resident_router_panel",
                **group,
            )
            ready = [
                access(
                    name + ".fp32_write",
                    [converted],
                    fp32_bytes,
                    segments=width,
                    **group,
                )
            ]
        panel_memory = {}
        if router_panel:
            operand_beats, scratch_beats, result_beats = panel_beats(
                h, cols, drain_dirty_weight=reference_sram
            )
            if local_router:
                operand_beats, scratch_beats, result_beats = local_panel_beats()
            panel_memory = {
                "sram_beats": operand_beats,
                "sram_traffic_class": "router_panel",
            }
        operands = access(
            name + ".fp32_read",
            ready,
            width * beat_bytes(operand_beats) if local_router else fp32_bytes,
            segments=width,
            **panel_memory,
            **group,
        )
        panel_fields = {
            "shape": [1, h, cols],
            "dtype": "fp32",
            "per_core_work": True,
            "ir_key": "resident_router_panel",
            **group,
        }
        if local_router:
            operands = add(
                "router_panel_control",
                name + ".panel_control",
                [operands],
                **panel_fields,
            )
        product = add(
            "router_panel_cube" if router_panel else "gemm",
            name + ".panel",
            [operands],
            **panel_fields,
        )
        result_memory = {}
        result_bytes = 4 * experts
        if router_panel:
            if scratch_beats:
                scratch = access(
                    name + ".panel_scratch",
                    [product],
                    width * sum(size * (r + w) for size, r, w in scratch_beats),
                    segments=width,
                    sram_beats=scratch_beats,
                    sram_traffic_class="router_panel",
                    **group,
                )
                product = add(
                    "router_panel_reduce",
                    name + ".panel_reduce",
                    [scratch],
                    **panel_fields,
                )
            result_memory = {
                "sram_beats": result_beats,
                "sram_traffic_class": "router_panel",
            }
            result_bytes = 256 * width
        written = access(
            name + ".panel_write",
            [product],
            result_bytes,
            segments=width,
            **result_memory,
            **group,
        )
        pieces = [written] if first == 0 else []
        for core in peers:
            piece = access(
                name + ".panel_read", [written], 4 * cols, core=core, cores=1
            )
            flow = add(
                "noc",
                name + ".logits_return",
                [piece],
                bytes=4 * cols,
                core=core,
                cores=1,
                src=base_router + core // 34 * 40 + core % 34,
                dst=base_router,
                output_row_offset=(core - first) * cols,
            )
            owner_storage = {"buffer_id": owner_buffer} if router_owner else {}
            pieces.append(
                access(
                    name + ".logits_receive",
                    [flow, *owner_ready],
                    4 * cols,
                    cores=1,
                    **owner_storage,
                )
            )
        if router_owner:
            assembled = owner_phase(name + ".logits", pieces, "join", owner_buffer)
        else:
            assembled = access(
                name + ".logits", pieces, 4 * experts, cores=1, dtype="fp32"
            )
        if local_router:
            return [assembled], buffer, owner_buffer
        bias_ready = access(
            name + ".bias_fp32",
            [reserve],
            4 * experts,
            cores=1,
            tensor=bias["tensor_id"],
            dtype="fp32",
        )
        return [assembled, bias_ready], buffer, owner_buffer

    def experts_ff(name, dep, card, dtype, expert=None):
        meta = {} if expert is None else {"expert_id": expert}
        routed = expert is not None
        use_packed = packed_experts and all(v % 32 == 0 for v in (h, inter))
        down_ready = []
        inputs = dep
        buffer_id = None
        # Routed HBM prefetch and all decoded weight storage share the finite
        # expert staging pool. Reserving the largest lane is conservative.
        if routed or use_packed:
            matrix = 0
            if routed:
                matrix = (
                    packed_bytes(h, inter, dtype)
                    if use_packed
                    else (h * inter + 1) // 2 + (h * inter + 31) // 32
                )
            buffer_id = f"expert/{len(ops)}"
            if use_packed:
                per_core = (
                    LOCAL_PACKED_ARENA[dtype]
                    if local_packed
                    and all(
                        (rank, cols) in LOCAL_PACKED_SHAPES
                        for rank, out in ((h, inter), (inter, h))
                        for _, _, cols in column_runs(out)
                    )
                    else staging_per_core(h, inter, dtype, routed)
                )
                extra = {"reservation_bytes_per_core": per_core}
            else:
                extra = {}
            hold = add(
                "reserve",
                name + ".stage_acquire",
                dep,
                card,
                bytes=3 * matrix if routed else 136 * per_core,
                buffer_id=buffer_id,
                **extra,
            )
            inputs = [hold]

            def prefetch(parents, size, stage):
                return [
                    access(
                        name + ".prefetch",
                        parents,
                        (size + 7 - port) // 8,
                        "hbm",
                        card,
                        port=port,
                        buffer_id=buffer_id,
                        stage=stage,
                        **meta,
                    )
                    for port in range(8)
                    if (size + 7 - port) // 8
                ]

            if routed:
                dep = prefetch([hold], 2 * matrix, "gate+up")
                # The down matrix can fill while gate/up projections execute.
                down_ready = prefetch(dep, matrix, "down")
            else:
                dep = inputs

        def project(suffix, activation, weights, k, n):
            role = name + suffix
            if use_packed:
                return packed_projection(
                    role, activation, weights, k, n, dtype, card, buffer_id
                )
            deps = weights if suffix != ".w2" and routed else activation + weights
            return cube(role, list(dict.fromkeys(deps)), 1, k, n, dtype, card=card)

        p = project(".w1", inputs, dep, h, inter)
        # Full native shard images use one arena per reserved lane. Gate and
        # up projections share it; hold the small output of gate for SwiGLU.
        arena = local_packed and use_packed and per_core == LOCAL_PACKED_ARENA[dtype]
        q = project(".w3", [*inputs, p] if arena else inputs, dep, h, inter)
        activation_name = name + ".clamp_swiglu_weight"
        if swiglu_model:
            ((first, count, cols),) = column_runs(inter)
            reads, writes, _ = SWIGLU_LANES[name]
            lanes = {"core": first, "cores": count}

            def local(suffix, dependencies, beats):
                return access(
                    activation_name + suffix,
                    dependencies,
                    count * sum(size * (r + w) for size, r, w in beats),
                    card=card,
                    segments=count,
                    sram_beats=beats,
                    sram_traffic_class="swiglu",
                    **lanes,
                    **meta,
                )

            pre = local(".sram_read", [p, q], reads)
            act = add(
                "swiglu",
                activation_name,
                [pre],
                card,
                shape=[1, cols],
                dtype="bf16",
                layout="contiguous",
                tile=[1, cols],
                per_core_work=True,
                native_opcode=name,
                **lanes,
                **meta,
            )
            act = local(".sram_write", [act], writes)
        else:
            act = calc(activation_name, [p, q], inter, card=card, repeats=6, **meta)
        joined = gather_tp(name + ".activation", act, card, inter)
        result = project(".w2", [joined], down_ready if routed else inputs, inter, h)
        if buffer_id is not None:
            # Shared W2 is the semantic contribution consumed by moe.combine.
            if not routed:
                ops[result]["name"] = "shared.w2.output_ready"
            return add(
                "release",
                "expert.stage_release" if routed else "shared.w2",
                [result],
                card,
                buffer_id=buffer_id,
            )
        return result

    prev = {}
    att_dtype = "fp32" if reduced else "fp8"
    for s in range(args.decode_steps):
        for r in range(args.batch_size):
            layer = -1
            owner = r % 8
            pos = args.context_len + s
            token = dec["initial_tokens"][r] if s == 0 else dec["tokens"][r][s - 1]
            t = access("embedding", [prev[r]] if r in prev else [], h * 2, token=token)
            carried_pre = t  # first layer uses identity mix
            for layer in range(40):
                d = decisions[r, s, layer]
                ids = d["experts"]
                sel = d["selected_kv"]
                ratio = cfg["compress_ratios"][layer]
                valid = (pos + 1) // ratio if ratio else 0
                if (
                    len(ids) != 6
                    or len(set(ids)) != 6
                    or not all(0 <= i < cfg["n_routed_experts"] for i in ids)
                ):
                    raise ValueError("invalid top-6")
                if (
                    len(d["weights"]) != 6
                    or not all(math.isfinite(v) and v >= 0 for v in d["weights"])
                    or not math.isclose(sum(d["weights"]), 1.5, rel_tol=0.001)
                ):
                    raise ValueError("invalid routing weights")
                if (
                    d["position"] != pos
                    or len(sel) != min(valid, cfg["index_topk"])
                    or len(set(sel)) != len(sel)
                    or any(not 0 <= p < valid for p in sel)
                ):
                    raise ValueError("invalid KV selection")
                if layer in (1, 14):
                    rows = d["engram_rows"]
                    col = cfg["engram_head_dim"]
                    if len(rows) != 3 * cfg["engram_n_heads"]:
                        raise ValueError("invalid engram row count")
                    if engram_endpoints:
                        replies = [engram_lookup(t, rows, col)]
                    else:
                        lookup = calc("engram.hash", [t], len(rows), "hash")
                        replies = []
                        for target, count in sorted(
                            Counter(x % 8 for x in rows).items()
                        ):
                            req = net(
                                "engram.request", [lookup], count * 8, owner, target
                            )
                            val = access(
                                "engram.rows",
                                [req],
                                count * (col + math.ceil(col / 32)),
                                "hbm",
                                target,
                                geometry="gather",
                                segments=count,
                                row_ids=[x for x in rows if x % 8 == target],
                            )
                            replies.append(
                                net(
                                    "engram.return",
                                    [val],
                                    count * (col + math.ceil(col / 32)),
                                    target,
                                    owner,
                                )
                            )
                    projected = (
                        engram_projection(replies[0], len(rows) * col, 5 * h)
                        if packed_engram
                        else cube("engram.wkv", replies, 1, len(rows) * col, 5 * h)
                    )
                    t = (
                        engram_residual_update(t, projected)
                        if gate_model
                        else calc(
                            "engram.normalized_gate",
                            [t, projected],
                            4 * h,
                            "reduction",
                            repeats=8,
                            cores=1 if packed_engram else 136,
                        )
                    )

                def mix(name, t):
                    projection = name + ".coefficients"
                    mix = (
                        mhc_projection(projection, t)
                        if mhc_native
                        else cube(projection, [t], 1, 4 * h, 24, "fp32")
                    )
                    if local_operators and not reduced:
                        if mhc_native:
                            mix = access(
                                name + ".sinkhorn.code_prefetch",
                                [mix],
                                sum(
                                    n * (r + w) for n, r, w in CONTINUOUS_PREFETCH_BEATS
                                ),
                                core=0,
                                cores=1,
                                segments=1,
                                sram_beats=CONTINUOUS_PREFETCH_BEATS,
                                sram_traffic_class=CONTINUOUS_MODEL,
                            )
                        normalized = (
                            mhc_owner(
                                name + ".coefficient_rms", [t, mix], "mhc-coeff-rms"
                            )
                            if mhc_native
                            else calc(
                                name + ".coefficient_rms",
                                [t, mix],
                                4 * h,
                                "reduction",
                                dtype="fp32",
                                layout="contiguous",
                                repeats=2,
                                ir_key="mhc_coefficient_rms",
                                cores=1,
                            )
                        )
                        return local_core(
                            name + ".sinkhorn",
                            [normalized],
                            "sinkhorn-after-rms" if mhc_native else "sinkhorn",
                            local_witness="mhc_sinkhorn",
                        )
                    return calc(
                        name + ".sinkhorn",
                        [mix],
                        16,
                        "reduction",
                        repeats=40,
                        ir_key="mhc",
                    )

                attn_residual = t
                pre = mix("mhc.attention", t)
                x = (
                    mhc_owner(
                        "attention.hc_pre_rms",
                        [t, carried_pre],
                        "mhc-pre",
                        branch="attn",
                        identity=layer == 0,
                    )
                    if mhc_native
                    else calc(
                        "attention.hc_pre_rms",
                        [t, carried_pre],
                        4 * h,
                        "reduction",
                        repeats=6,
                        ir_key="norm",
                    )
                )
                broadcast = x
                if not pack_model:
                    broadcast = add(
                        "noc",
                        "tp.hidden_broadcast",
                        [x],
                        bytes=h * 2,
                        src=owner * 160,
                        destinations=[owner * 160 + i * 40 for i in (1, 2, 3)],
                        priority="collective",
                    )
                qa = cube("attention.q_a", [broadcast], 1, h, qr, att_dtype)
                if query_model:
                    gamma = resident[f"layers.{layer}.attn.q_norm.weight"]
                    ready = owner_kernel(
                        "attention.q_norm",
                        [qa],
                        gamma,
                        [1, qr],
                        2 * qr,
                        query_norm.PROFILE,
                        "query_norm",
                        "query_rms",
                        "bf16",
                    )
                    norm = ready
                    if not pack_model:
                        root = owner * 160
                        read = access(
                            "attention.q_norm.publish_read", [ready], 2 * qr, cores=1
                        )
                        norm = add(
                            "noc",
                            "attention.q_norm.multicast",
                            [read],
                            bytes=2 * qr,
                            src=root,
                            destinations=[
                                root + i // 34 * 40 + i % 34 for i in range(1, 136)
                            ],
                            priority="collective",
                            cores=1,
                        )
                else:
                    norm = calc("attention.q_norm", [qa], qr, "reduction", repeats=4)
                q = cube("attention.q_b", [norm], 1, qr, heads * hd, att_dtype)
                if rope_model:
                    ops[q]["output_column_partition"] = (
                        "owner-contiguous" if dense_model else "balanced-contiguous-136"
                    )
                    q, q_lanes = rope.append(
                        "query",
                        q,
                        add,
                        access,
                        owner,
                        s,
                        layer >= 2,
                        hardware["rope_constants"]["offset"],
                        projection_on_owner=dense_model,
                    )
                else:
                    q = calc(
                        "attention.rope", [q], heads * cfg["rope_head_dim"], repeats=5
                    )
                kv = cube("attention.window_kv", [broadcast], 1, h, hd, att_dtype)
                window = min(pos + 1, 128)
                if window_model:
                    ops[kv]["output_column_partition"] = (
                        "owner-contiguous" if dense_model else "balanced-contiguous-136"
                    )
                    swa, swa_lanes, window_reads[r, layer] = window_native.pipeline(
                        kv,
                        resident[f"layers.{layer}.attn.kv_norm.weight"],
                        r,
                        layer,
                        pos,
                        s,
                        hardware["rope_constants"]["offset"],
                        window_reads.get((r, layer)),
                        add,
                        access,
                        ops,
                    )
                else:
                    kv = calc(
                        "attention.kv_norm_rope_quant", [kv], hd, "quant", repeats=5
                    )
                    ring = access(
                        "swa.append",
                        [kv],
                        hd + math.ceil(hd / 32),
                        ring_position=pos % 128,
                        version=pos + 1,
                    )
                    swa = access("swa.read", [ring], window * (hd + math.ceil(hd / 32)))
                    if online_attention:
                        swa = calc(
                            "attention.swa_unpack", [swa], window * hd, "dequant"
                        )
                inputs = [q, swa]
                if layer in compressor.SOURCE_LAYERS:
                    if compressor_model:
                        latent = compressor_latent(x, ratio, pos)
                    else:
                        latent = cube(
                            "compressor.projection",
                            [x],
                            1,
                            h,
                            hd,
                            "fp32" if ratio == 2 else "bf16",
                        )
                        if ratio == 2:
                            gate = cube("compressor.gate", [x], 1, h, hd, "fp32")
                            latent = access(
                                "compressor.partial",
                                [latent, gate],
                                2 * hd * 4,
                                version=pos + 1,
                            )
                        backing = latent
                        if (pos + 1) % ratio == 0:
                            latent = calc(
                                "compressor.pool_norm",
                                [latent],
                                hd * ratio,
                                "reduction",
                                repeats=5,
                            )
                        else:
                            latent = None
                    if latent is not None:
                        ik = cube("index.key_projection", [latent], 1, hd, iw, "bf16")
                        if index_pack_model:
                            packed, pack_lanes = index_pack.pipeline(
                                "source",
                                ik,
                                latent,
                                resident[f"layers.{layer}.attn.indexer.k_norm.weight"],
                                owner,
                                s,
                                pos,
                                ratio,
                                hardware,
                                add,
                                access,
                                ops,
                            )
                            packed = index_pack.source_publication(
                                packed, pack_lanes, owner, r, layer, add, access
                            )
                        else:
                            packed = calc(
                                "kv.index_rotate_pack",
                                [ik, latent],
                                hd + iw,
                                "quant",
                                repeats=4,
                            )
                        backing = access(
                            "kv.append",
                            [packed],
                            main_bytes + index_bytes,
                            "hbm",
                            source=layer,
                            version=valid,
                            offset=(valid - 1) * (main_bytes + index_bytes),
                        )
                        if compressor_model:
                            kv_versions[r, layer] = backing
                        if index_pack_model:
                            add(
                                "release",
                                "kv.index_rotate_pack.ready",
                                [backing],
                                **pack_lanes,
                            )
                if compressor_model:
                    kv_source = spec["kv_source_by_layer"][layer]
                    visible = kv_versions.get((r, kv_source))
                    backing_nodes = [visible] if visible is not None else []
                else:
                    backing_nodes = [backing] if ratio else []
                if layer in cfg["index_source_layers"] and valid:
                    ikq = cube("index.q_projection", [norm], 1, qr, ih * iw, att_dtype)
                    weights = cube("index.weights", [x], 1, h, ih, "bf16")
                    scan = access(
                        "index.full_scan",
                        [x, *backing_nodes] if compressor_model else backing_nodes,
                        valid * index_bytes,
                        "hbm",
                        source=spec["kv_source_by_layer"][layer],
                    )
                    if index_pack_model:
                        ops[ikq].update(
                            output_column_partition=(
                                "owner-contiguous"
                                if dense_model
                                else "balanced-contiguous-136"
                            ),
                            output_dtype="bf16",
                        )
                        iq, query_lanes = index_pack.pipeline(
                            "query",
                            ikq,
                            None,
                            None,
                            owner,
                            s,
                            pos,
                            ratio,
                            hardware,
                            add,
                            access,
                            ops,
                        )
                    else:
                        iq = calc(
                            "index.q_rope_quant", [ikq], ih * iw, "quant", repeats=3
                        )
                    local_index = index_model and valid in index_native.WIDTHS
                    if local_index:
                        keys, local_weights = index_inputs_on_owner(weights, scan)
                        dots = index_stage("dot", [iq, keys], valid)
                        if index_pack_model:
                            add(
                                "release",
                                "index.q_rope_quant.ready",
                                [dots],
                                **query_lanes,
                            )
                        score = index_stage("reduce", [dots, *local_weights], valid)
                    else:
                        score = cube(
                            "index.score",
                            [iq, scan],
                            ih,
                            iw,
                            valid,
                            "fp4",
                            weight=False,
                        )
                        if index_pack_model:
                            add(
                                "release",
                                "index.q_rope_quant.ready",
                                [score],
                                **query_lanes,
                            )
                        score = calc(
                            "index.rectify_weight_reduce",
                            [score, weights],
                            valid * ih,
                            "reduction",
                            repeats=3,
                        )
                    if layer == 20:
                        candidate = (
                            index_stage("candidate", [score], valid)
                            if local_index
                            and ("candidate", valid) in index_native.PROFILES
                            else calc(
                                "index.candidate_blocks",
                                [score],
                                math.ceil(valid / 8),
                                "topk",
                                k=min(2047, max(0, math.ceil(valid / 8) - 1)),
                            )
                        )
                    elif layer > 20:
                        score = (
                            index_stage("mask", [score, candidate], valid)
                            if local_index and ("mask", valid) in index_native.PROFILES
                            else calc("index.candidate_mask", [score, candidate], valid)
                        )
                    selected = (
                        index_stage("select-all", [score], valid)
                        if local_index and sel == list(range(valid))
                        else calc("index.select", [score], valid, "topk", k=len(sel))
                    )
                if ratio and valid:
                    gather = access(
                        "kv.selected",
                        (
                            [norm, *backing_nodes, selected]
                            if kv_unpack_model
                            else [*backing_nodes, selected]
                        ),
                        len(sel) * main_bytes,
                        "hbm",
                        geometry="gather",
                        segments=len(sel),
                        decision_ref=[r, s, layer],
                        source=spec["kv_source_by_layer"][layer],
                        version=valid,
                    )
                    if kv_unpack_model and len(sel) in kv_unpack.PROFILES:
                        decoded, kv_lanes = kv_unpack.pipeline(
                            gather, len(sel), owner, add, access, ops
                        )
                        inputs.append(decoded)
                    else:
                        inputs.append(
                            calc("kv.unpack", [gather], len(sel) * hd, "dequant")
                        )
                width = min(pos + 1, 128) + len(sel)
                if online_attention:
                    val = attention(inputs, width, heads, hd)
                else:
                    dot = cube(
                        "attention.scores",
                        inputs,
                        heads,
                        hd,
                        width,
                        "bf16",
                        weight=False,
                    )
                    sm = calc(
                        "attention.softmax_sink",
                        [dot],
                        heads * width,
                        "reduction",
                        repeats=6,
                    )
                    val = cube(
                        "attention.values", [sm], heads, width, hd, "bf16", weight=False
                    )
                if rope_model:
                    if (
                        kv_unpack_model
                        and ratio
                        and valid
                        and len(sel) in kv_unpack.PROFILES
                    ):
                        add("release", "kv.unpack.ready", [val], **kv_lanes)
                    if window_model:
                        add("release", "attention.swa_unpack.ready", [val], **swa_lanes)
                    release = add("release", "attention.rope.ready", [val], **q_lanes)
                    val, inverse_lanes = rope.append(
                        "inverse",
                        release,
                        add,
                        access,
                        owner,
                        s,
                        layer >= 2,
                        hardware["rope_constants"]["offset"],
                        projection_on_owner=dense_model,
                    )
                    val, oa_lanes = rope.output_gather(
                        val, inverse_lanes, add, access, owner
                    )
                else:
                    val = calc(
                        "attention.inverse_rope_quant",
                        [val],
                        heads * hd,
                        "quant",
                        repeats=2,
                    )
                oa = cube(
                    "attention.o_a", [val], 1, heads * hd // og, orr, "bf16", groups=og
                )
                if rope_model:
                    add(
                        "release",
                        "attention.inverse_rope_quant.output_release",
                        [oa],
                        **oa_lanes,
                    )
                ob = cube("attention.o_b", [oa], 1, og * orr, h, att_dtype)
                name = "mhc.attention.post"
                dependencies = [attn_residual, ob, pre]
                t = (
                    mhc_owner(name, dependencies, "mhc-post")
                    if mhc_native
                    else calc(name, dependencies, 4 * h, repeats=6)
                )
                for projection_name, buffer in dense_outputs:
                    add(
                        "release",
                        projection_name + ".output_release",
                        [t],
                        core=0,
                        cores=1,
                        buffer_id=buffer,
                    )
                dense_outputs.clear()
                ffn_residual = t
                attn_pre = pre
                pre = mix("mhc.ffn", t)
                carried_pre = pre
                x = (
                    mhc_owner("ffn.hc_pre_rms", [t, attn_pre], "mhc-pre", branch="ffn")
                    if mhc_native
                    else calc(
                        "ffn.hc_pre_rms",
                        [t, attn_pre],
                        4 * h,
                        "reduction",
                        repeats=6,
                        ir_key="norm",
                    )
                )
                if router_tp:
                    route_inputs, router_buffer, owner_buffer = router_projection(x)
                    route_cores = 1
                else:
                    route_inputs = [
                        cube(
                            "router.logits", [x], 1, h, cfg["n_routed_experts"], "fp32"
                        )
                    ]
                    route_cores = 136
                if router_owner:
                    rt = owner_phase(
                        "router.sqrt_softplus_bias", route_inputs, "score", owner_buffer
                    )
                    rt = owner_phase(
                        "router.top6_normalize",
                        [rt],
                        "rank",
                        owner_buffer,
                        [r, s, layer],
                    )
                    rt = add(
                        "release",
                        "router.owner_release",
                        [rt],
                        cores=1,
                        buffer_id=owner_buffer,
                    )
                else:
                    rt = calc(
                        "router.sqrt_softplus_bias",
                        route_inputs,
                        cfg["n_routed_experts"],
                        repeats=5,
                        ir_key="router",
                        cores=route_cores,
                    )
                    rt = calc(
                        "router.top6_normalize",
                        [rt],
                        cfg["n_routed_experts"],
                        "topk",
                        k=6,
                        ir_key="router",
                        decision_ref=[r, s, layer],
                        cores=route_cores,
                    )
                if router_tp:
                    rt = add(
                        "release",
                        "router.stage_release",
                        [rt],
                        buffer_id=router_buffer,
                        core=router_first_core(layer),
                        cores=ROUTER_CORES,
                    )
                shared = experts_ff("shared", [x], owner, "fp8")
                returns = {}
                for rank, i in enumerate(ids):
                    card = i % 8
                    disp = net("ep.dispatch", [rt], h * 2 + 4, owner, card)
                    exp = experts_ff("expert", [disp], card, "fp4", i)
                    ret = net("ep.combine_return", [exp], h * 2, card, owner)
                    ops[disp].update(expert_id=i, rank=rank, weight=d["weights"][rank])
                    if combine_model:
                        ops[ret]["expert_id"] = i
                    returns[i] = ret
                joined = (
                    combine_expert_results(shared, returns)
                    if combine_model
                    else calc(
                        "moe.combine", [shared, *returns.values()], 7 * h, "reduction"
                    )
                )
                name = "mhc.ffn.post"
                dependencies = [ffn_residual, joined, pre]
                t = (
                    mhc_owner(name, dependencies, "mhc-post")
                    if mhc_native
                    else calc(name, dependencies, 4 * h, repeats=6)
                )
            layer = 40
            norm = (
                owner_kernel(
                    "output.hc_pre_norm",
                    [t, carried_pre],
                    resident["norm.weight"],
                    [4, h],
                    h * 8 + 16,
                    lm_head.NORM,
                    "output_norm",
                    "output_head_norm",
                    "fp32",
                )
                if norm_model
                else calc(
                    "output.hc_pre_norm",
                    [t, carried_pre],
                    4 * h,
                    "reduction",
                    repeats=6,
                    ir_key="norm",
                )
            )
            lm = (
                vocabulary_head(norm)
                if lm_model
                else cube("lm_head", [norm], 1, h, cfg["vocab_size"], "bf16")
            )
            token = dec["tokens"][r][s]
            prev[r] = (
                select_token(lm, token)
                if token_model
                else calc(
                    "token.select", [lm], cfg["vocab_size"], "topk", k=1, token=token
                )
            )
            endpoints.append(prev[r])
    write(bundle / "ir_catalog.json", templates.records)
    plan = {
        "schema_version": "wse-event-plan-1",
        "operations": ops,
        "cost_parameters": cost_parameters,
        "cost_profile_version": next(
            version
            for enabled, version in (
                (lm_model or norm_model, "wse-component-v17"),
                (token_model, "wse-component-v16"),
                (unpack_model, "wse-component-v15"),
                (combine_model, "wse-component-v14"),
                (local_router, "wse-component-v13"),
                (local_packed, "wse-component-v12"),
                (streamed_attention and not reduced, "wse-component-v11"),
                (local_operators and not reduced, "wse-component-v10"),
                (swiglu_model, "wse-component-v9"),
                (bank_merge, "wse-component-v8"),
                (engram_endpoints and not packed_engram, "wse-component-v6"),
                (packed_engram, "wse-component-v7"),
                (packed_experts, "wse-component-v5"),
                (online_attention, "wse-component-v4"),
                (tp_enabled, "wse-component-v3"),
                (True, "wse-component-v2"),
            )
            if enabled
        ),
        "engram_packed_wkv": ENGRAM_MODEL if packed_engram else None,
        "engram_endpoint_transport": engram_endpoints,
        "engram_unpack_model": engram_unpack.MODEL if unpack_model else None,
        "engram_gate_model": engram_gate.MODEL if gate_model else None,
        "compressor_native_model": compressor.MODEL if compressor_model else None,
        "index_native_model": index_native.MODEL if index_model else None,
        "compressor_initial_slot": (
            {"slot": 0, "version": args.context_len, "source": "prefill"}
            if compressor_model and args.context_len % 2
            else None
        ),
        "engram_panel_model": engram_panel.MODEL if panel_model else None,
        "engram_band_context_model": (
            engram_panel.CONTEXT_MODEL if panel_model else None
        ),
        "hbm_return_merge_model": HBM_RETURN_MODEL if bank_merge else None,
        "engram_gather_ejection_model": (
            ENGRAM_EJECTION_MODEL
            if packed_engram and hardware.get("engram_gather_ejection", False)
            else None
        ),
        "ep_source_queue_model": (
            EP_SOURCE_MODEL if hardware.get("ep_source_fifo") else None
        ),
        "collective_source_queue_model": (
            COLLECTIVE_SOURCE_MODEL if hardware.get("collective_source_fifo") else None
        ),
        "resident_tp_readiness": tp_enabled,
        "resident_router_model": ROUTER_MODEL if router_tp else None,
        "router_cast_service_model": CAST_MODEL if router_cast else None,
        "router_panel_service_model": PANEL_MODEL if router_panel else None,
        "router_owner_service_model": ROUTER_OWNER_MODEL if router_owner else None,
        "router_memory_policy": router_memory,
        "router_local_model": ROUTER_CORE_MODEL if local_router else None,
        "router_return_model": (
            ROUTER_RETURN_MODEL
            if router_tp and hardware.get("short_router_return_waves", False)
            else None
        ),
        "online_attention_model": ONLINE_ATTENTION if online_attention else None,
        "online_attention_sram_model": ATTENTION_SRAM_MODEL if attention_sram else None,
        "streamed_attention_model": (
            STREAMED_ATTENTION_MODEL if streamed_attention else None
        ),
        "packed_expert_model": PACKED_EXPERTS if packed_experts else None,
        "packed_expert_sram_model": PACKED_SRAM if packed_sram else None,
        "packed_local_model": LOCAL_PACKED_MODEL if local_packed else None,
        "swiglu_lane_model": SWIGLU_MODEL if swiglu_model else None,
        "moe_combine_model": moe_combine.MODEL if combine_model else None,
        "token_selection_model": greedy.MODEL if token_model else None,
        "lm_head_model": lm_head.MODEL if lm_model else None,
        "index_projection_model": index_projection.MODEL if projection_model else None,
        "activation_pack_model": activation_pack.MODEL if pack_model else None,
        "rope_model": rope.MODEL if rope_model else None,
        "window_model": window_native.MODEL if window_model else None,
        "kv_unpack_model": kv_unpack.MODEL if kv_unpack_model else None,
        "index_pack_model": index_pack.MODEL if index_pack_model else None,
        "dense_projection_model": dense_projection.MODEL if dense_model else None,
        "query_norm_model": query_norm.MODEL if query_model else None,
        "output_norm_model": lm_head.NORM_MODEL if norm_model else None,
        "mhc_stream_model": mhc_streams.MODEL if mhc_native else None,
        "mhc_continuous_model": (
            CONTINUOUS_MODEL if mhc_native and local_operators and not reduced else None
        ),
        "local_mhc_engram_model": (
            LOCAL_CORE_MODEL if local_operators and not reduced else None
        ),
        "engram_hash_primes": engram_primes if local_operators and not reduced else {},
        "hardware": hardware,
        "output_ids": endpoints,
        "batch_size": args.batch_size,
        "context_len": args.context_len,
        "decode_steps": args.decode_steps,
        "value_mode": dec["mode"],
        "scope": "reduced-replay" if reduced else "full-shape",
        "decision_sha256": hashlib.sha256(
            (bundle / "decisions.json").read_bytes()
        ).hexdigest(),
        "parameter_shapes": cfg,
        "model_revision": spec["revision"],
        "assumptions": [
            "TP136 resource group with interdie activation fanout via 4 representatives; Q-A, O-A and SwiGLU use four-way interdie allgather; within-die fanout approximated at representative",
            "all routed weights streamed per expert invocation, no reuse across requests",
            "packed expert lanes decode K128/N32 panels before FP32 CUBE, charge FP32 SRAM writes/reads and hold conservative distinct buffers until each expert returns; activation placement follows its existing dispatch/TP dependencies",
            "eligible FP4 SRAM phases use untimed request histograms including instruction fetch; their batch service shares the local SRAM port. Validation doorbells and boot traffic are excluded; packed HBM prefetch and local staging remain explicit",
            "logical BF16 GEMM template with packed backing/activation quant cost, grouped O projection",
            "eligible same-dtype resident dense matrices use audited cyclic output rows and independent SRAM-read/compute dependencies per equivalent run; logical activation predecessors remain shared",
            *(
                [
                    "LM-head BF16 shards are transposed once during initialization; final mHC streams and mix are handed to the owner before local input staging. Native residual time aggregates all execution units and issue stalls; local requests are batched."
                ]
                if lm_model or norm_model
                else []
            ),
            "single owner per request; persistent long KV with full-scan index, sparse selected reads",
            "Engram row modulo-8 placement; controller stripe (row // 8) % 8, packed controller-to-owner reply and single-core row unpack are target assumptions",
            "HBM routers serialize logical source flows until the active reply drains; the fast planner groups Engram rows per controller",
            "full-shape Engram WKV uses resident 32-row FP8 panels, row-aligned scale placement, 136-core input multicast, finite FP32 staging and BF16 output gather",
            "native mHC uses one FP32 coefficient output per resident core, collective BF16 residual fanout to the active lanes, returned FP32 slots on the request owner, and a BF16 gamma vector brought from its audited SRAM core",
            "mHC residual and sublayer output dependencies feed owner staging before the local timing window; materialization and the gamma/TP transfers are scheduled outside the paired kernel window",
            "the online attention model maps a head to one PE, uses an owner-root staging read and routes BF16 KV tile multicast; Q layout and decoded owner-root residency are target assumptions",
            "checkpoint audit is a conservative full-size capacity budget even in reduced replay",
        ],
    }
    from .semantic_ir import capture

    if hardware.get("engram_code_residency"):
        from .engram_code import attach

        attach(plan, mem)
        write(bundle / "memory_report.json", mem)
        write(bundle / "capacity_grid.json", grid(mem, args.decode_steps))
        write(bundle / "code_residency.json", plan["engram_code_residency"])
    if hardware.get("dense_code_residency"):
        from .dense_code import attach as attach_dense_code

        attach_dense_code(plan, mem)
        write(bundle / "memory_report.json", mem)
        write(bundle / "capacity_grid.json", grid(mem, args.decode_steps))
        write(bundle / "dense_code_residency.json", plan["dense_code_residency"])
    if hardware.get("owner_code_residency"):
        from .owner_code import attach as attach_owner_code

        attach_owner_code(plan, mem)
        write(bundle / "memory_report.json", mem)
        write(bundle / "capacity_grid.json", grid(mem, args.decode_steps))
        write(bundle / "owner_code_residency.json", plan["owner_code_residency"])
    if hardware.get("mhc_owner_code_residency"):
        from .owner_code import attach as attach_owner_code

        attach_owner_code(plan, mem, "mhc_owner")
        write(bundle / "memory_report.json", mem)
        write(bundle / "capacity_grid.json", grid(mem, args.decode_steps))
        write(
            bundle / "mhc_owner_code_residency.json", plan["mhc_owner_code_residency"]
        )
    if hardware.get("mhc_code_residency"):
        from .mhc_code import attach as attach_mhc_code

        placements = {
            r["tensor_id"]: r
            for r in json.loads((bundle / "tensor_placement.json").read_text())
        }
        attach_mhc_code(plan, mem, placements)
        write(bundle / "memory_report.json", mem)
        write(bundle / "capacity_grid.json", grid(mem, args.decode_steps))
        write(bundle / "mhc_code_residency.json", plan["mhc_code_residency"])
    capture(bundle / "composites", deps, plan)
    write(bundle / "plan.json", plan)
