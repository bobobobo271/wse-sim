"""Owner BF16 activation to FP8 payload and one E8M0 scale per 32 elements."""

MODEL = "ssm-bf16-activation-pack-fp8-e8m0-v1"
WIDTHS = {
    "attention.q_a": 5120,
    "attention.q_b": 1280,
    "attention.window_kv": 5120,
    "attention.o_b": 8192,
    "index.q_projection": 1280,
}
# Local read and write beats, non-SRAM cycles, allocated bytes at a 10 ns first response.
PROFILES = {
    1280: (((64, 474, 0), (128, 130, 0)), ((128, 0, 840),), 11691, 71936),
    5120: (((64, 1097, 0), (128, 841, 0)), ((128, 0, 3628),), 20567, 268288),
    8192: (((64, 588, 0), (128, 1886, 0)), ((128, 0, 5940),), 32642, 414976),
}


def storage(width):
    # Separate 256-byte aligned arrays on each destination core.
    return sum((n + 255) // 256 * 256 for n in (width, width // 32))


def output_layout(width):
    return [
        {"dtype": "fp8_e4m3fn", "offset": 0, "bytes": width},
        {"dtype": "e8m0", "offset": (width + 255) // 256 * 256, "bytes": width // 32},
    ]


def witness(width):
    return f"activation_pack_{width}"


def check(rows, ops, owner, indexed):
    from .router_core import beat_bytes

    for product, width in WIDTHS.items():
        if product == "index.q_projection" and not indexed:
            continue
        name = product + ".activation_quant"

        def node(suffix, name=name):
            (value,) = rows[name + suffix]
            return value

        space = node(".output_reserve")
        reserve = node(".reserve")
        inputs = node(".input_store")
        read, stage, write = node(".sram_read"), node(""), node(".sram_write")
        publish, send, wave, replicas = (
            node(suffix)
            for suffix in (".ready", ".publish_read", ".multicast", ".replica_store")
        )
        consume = node(".replica_read")
        (gemm,) = rows[product]
        weight = None if gemm.get("dense_projection") else rows[product + ".operand"][0]
        release = node(".output_release")
        root = owner * 160
        size = width + width // 32
        beats_r, beats_w, _, capacity = PROFILES[width]
        producer = ops[space["deps"][0]]
        possible = {
            "attention.q_a": {"attention.hc_pre_rms", "attention.hc_pre_rms.ready"},
            "attention.window_kv": {
                "attention.hc_pre_rms",
                "attention.hc_pre_rms.ready",
            },
            "attention.q_b": {"attention.q_norm.ready"},
            "index.q_projection": {"attention.q_norm.ready"},
            "attention.o_b": {
                (
                    "attention.o_a"
                    if gemm.get("dense_projection")
                    else "attention.o_a.tp_join"
                )
            },
        }
        chain = (
            space,
            reserve,
            inputs,
            read,
            stage,
            write,
            publish,
            send,
            wave,
            replicas,
            consume,
        )
        if (
            producer["name"] not in possible[product]
            or space["deps"] != [producer["id"]]
            or any(
                producer[k] != stage[k] for k in ("request", "step", "layer", "card")
            )
            or weight is not None
            and weight["deps"] != space["deps"]
            or any(
                child["deps"] != [parent.get("code_ready_op", parent["id"])]
                for parent, child in zip(chain[:-1], chain[1:], strict=True)
            )
            or weight is not None
            and gemm["deps"] != [weight["id"], consume["id"]]
            or weight is None
            and rows[product + ".output_reserve"][0]["deps"] != [consume["id"]]
            or release["deps"] != [gemm["id"]]
            or stage["kind"] != "activation_pack"
            or stage["shape"] != [1, width]
            or (stage["dtype"], stage["output_dtype"], stage["local_witness"])
            != ("bf16", "fp8+e8m0", witness(width))
            or any(
                (n["card"], n["core"], n["cores"]) != (owner, 0, 1) for n in chain[1:9]
            )
            or reserve["bytes"] != capacity
            or inputs["bytes"] != 2 * width
            or space["bytes"] != 136 * storage(width)
            or space["reservation_bytes_per_core"] != storage(width)
            or any(
                n["buffer_id"] != space["buffer_id"]
                for n in (send, replicas, consume, release)
            )
            or any(
                n["buffer_id"] != reserve["buffer_id"]
                for n in (inputs, read, write, publish)
            )
            or write["packed_outputs"] != output_layout(width)
            or write["output_buffer_id"] != space["buffer_id"]
            or (
                consume["core"],
                consume["cores"],
                consume["segments"],
                consume["bytes"],
            )
            != (0, 136, 136, 136 * size)
            or wave["bytes"] != size
            or send["bytes"] != size
            or wave["src"] != root
            or wave["destinations"]
            != [root + c // 34 * 40 + c % 34 for c in range(1, 136)]
            or (
                replicas["core"],
                replicas["cores"],
                replicas["segments"],
                replicas["bytes"],
            )
            != (1, 135, 135, 135 * size)
        ):
            raise ValueError(
                f"{name} lost a BF16 producer, packed publication, or consumer"
            )
        for memory, beats in ((read, beats_r), (write, beats_w)):
            if memory["bytes"] != beat_bytes(beats) or memory["sram_beats"] != [
                list(row) for row in beats
            ]:
                raise ValueError(
                    "activation pack SRAM service differs from the native window"
                )
