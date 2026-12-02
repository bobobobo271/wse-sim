"""Verify controller merges and overlapping Engram waves against native WSE."""

import argparse
from pathlib import Path

from fast_accuracy import compare, native, route, save
from fast_runtime.engine import simulate
from fast_runtime.fabric import HBM_RETURN_MODEL


def cases():
    # Gate is 4 PGAS slots every 16 cycles, credit depth 16. Timings are
    # in NoC cycles. Each case keeps endpoints and offered payload fixed.
    yield "shared_controller_path", [(36, 0, 65536, 10), (37, 0, 65536, 10)], []
    yield "staggered_controllers", [(36, 0, 65536, 74), (37, 0, 65536, 10)], []
    yield "unequal_return_sizes", [(36, 0, 32768, 10), (37, 0, 98304, 10)], []
    yield "independent_paths", [(36, 0, 65536, 10), (37, 35, 65536, 10)], []
    yield "shared_suffix_different_destinations", [
        (36, 0, 65536, 10),
        (37, 39, 65536, 10),
    ], []
    srcs = [
        142,
        143,
        144,
        145,
        146,
        147,
        148,
        149,
        150,
        151,
        152,
        153,
        138,
        137,
        136,
        135,
    ]
    for name, src, n, release, dst, stagger in (
        ("both_returns_active", srcs, 65536, 3500, 0, False),
        ("late_wave", srcs, 65536, 7000, 0, False),
        ("staggered_wave", srcs, 65536, 7000, 0, True),
        ("narrow_wave", srcs[:8], 65536, 7000, 0, False),
        ("other_receiver", srcs, 65536, 7000, 16, False),
        ("one_controller", srcs, 98304, 4500, 0, False),
    ):
        controllers = [(36, dst, n, 10)]
        if name != "one_controller":
            controllers.append((37, dst, n, 10))
        wave = [
            (s, dst, 320, release + (i % 4) * 16 * stagger) for i, s in enumerate(src)
        ]
        yield name, controllers, wave


def check(binary, name, controllers, wave, output):
    jobs = controllers + wave
    ref, paths, visible, _, source, raw = native(
        binary, 16, False, [(src, [dst], n, t, 0) for src, dst, n, t in jobs], True
    )
    (output / f"{name}.stdin").write_text(source)
    (output / f"{name}.stdout").write_text(raw)
    ops = [
        {
            "id": i,
            "name": (
                "hbm.read_data" if i < len(controllers) else "engram.wkv.gather_rows"
            ),
            "kind": "noc",
            "card": 0,
            "src": src,
            "dst": dst,
            "bytes": n,
            "release_tick": t * 33,
            "deps": [],
        }
        for i, (src, dst, n, t) in enumerate(jobs)
    ]
    if any(paths[i] != set(route(src, dst)) for i, (src, dst, _, _) in enumerate(jobs)):
        raise ValueError("native route changed")
    expected = [visible[i][dst] for i, (_, dst, _, _) in enumerate(jobs)]
    result = {}
    for model in (None, HBM_RETURN_MODEL):
        stats, events = simulate(
            {"operations": ops, "hbm_return_merge_model": model}, trace_level="detail"
        )
        traffic = stats["traffic"]
        if not stats["drained"] or (
            traffic["network_payload_bytes"],
            traffic["received_payload_bytes"],
            traffic["network_edge_wire_bytes"],
        ) != (ref["injected"], ref["received"], ref["wire"]):
            raise ValueError("network did not conserve bytes and drain")
        completion = {x["id"]: x["end_tick"] for x in events}
        score = [
            compare(completion[i] - t * 33, expected[i] - t * 33)
            for i, (_, _, _, t) in enumerate(jobs)
        ]
        result[model or "legacy"] = {
            "controllers": score[: len(controllers)],
            "gather_flows": score[len(controllers) :],
        }
        if wave:
            first = min(t for _, _, _, t in wave) * 33
            result[model or "legacy"]["gather_tail"] = compare(
                max(completion[i] for i in range(len(controllers), len(jobs))) - first,
                max(expected[len(controllers) :]) - first,
            )
    improved = result[HBM_RETURN_MODEL]
    targets = improved["controllers"] + ([improved["gather_tail"]] if wave else [])
    return {
        "observations": result,
        "target_passed": all(abs(x["signed_relative_error"]) < 0.1 for x in targets),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    report = {
        name: check(args.native, name, controllers, wave, args.output)
        for name, controllers, wave in cases()
    }
    save(args.output / "summary.json", report)
    if not all(x["target_passed"] for x in report.values()):
        raise SystemExit("controller or aggregate gather timing exceeds 10 percent")


if __name__ == "__main__":
    main()
