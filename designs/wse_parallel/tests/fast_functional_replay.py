"""Validate decision-bearing dependency edges in a captured reduced replay."""

import argparse
import json
from collections import defaultdict
from pathlib import Path


def verify(output):
    def read(path):
        return json.loads((output / path).read_text())

    decisions = read("bundle/decisions.json")
    ops = read("bundle/plan.json")["operations"]
    trace = {e["id"]: e for e in read("timed_trace.json")["events"]}
    groups = defaultdict(lambda: defaultdict(list))
    for op in ops:
        groups[op["request"], op["step"], op["layer"]][op["name"]].append(op)
    if len(ops) != len(trace):
        raise ValueError("verification requires detailed retention for all operations")

    def precedes(a, b):
        if trace[a["id"]]["end_tick"] > trace[b["id"]]["start_tick"]:
            raise AssertionError(f"future decision {a['id']} -> {b['id']}")

    record = {(d["request_id"], d["step"], d["layer"]): d for d in decisions["layers"]}
    counts = defaultdict(int)
    for r in range(decisions["batch_size"]):
        latest = {}
        for s in range(decisions["decode_steps"]):
            pos = decisions["context_len"] + s
            embed = groups[r, s, -1]["embedding"][0]
            select = groups[r, s, 40]["token.select"][0]
            assert select["token"] == decisions["tokens"][r][s]
            assert embed["token"] == (
                decisions["initial_tokens"][r]
                if s == 0
                else decisions["tokens"][r][s - 1]
            )
            if s:
                old = groups[r, s - 1, 40]["token.select"][0]
                assert old["id"] in embed["deps"]
                precedes(old, embed)
                counts["feedback_edges"] += 1
            for layer in range(40):
                g = groups[r, s, layer]
                data = record[r, s, layer]
                router = g["router.top6_normalize"][0]
                assert router["decision_ref"] == [r, s, layer]
                transfers = g["ep.dispatch"]
                assert len(transfers) == 6
                for op in transfers:
                    rank = op["rank"]
                    assert router["id"] in op["deps"]
                    precedes(router, op)
                    assert (op["expert_id"], op["weight"]) == (
                        data["experts"][rank],
                        data["weights"][rank],
                    )
                    assert op["dst_card"] == op["expert_id"] % 8
                    counts["expert_contributions"] += 1
                assert len({o["rank"] for o in transfers}) == 6
                assert len(g["ep.combine_return"]) == 6
                end = g["moe.combine"][0]
                for op in g["ep.combine_return"]:
                    assert op["id"] in end["deps"]
                    precedes(op, end)
                append = g["swa.append"][0]
                assert (append["version"], append["ring_position"]) == (
                    pos + 1,
                    pos % 128,
                )
                rd = g["swa.read"][0]
                assert append["id"] in rd["deps"]
                precedes(append, rd)
                counts["swa_versions"] += 1
                if g["kv.append"]:
                    wr = g["kv.append"][0]
                    assert (
                        layer == data["kv_source"] and wr["version"] == data["kv_valid"]
                    )
                    latest[layer] = wr
                    counts["long_kv_appends"] += 1
                if g["index.select"]:
                    index = g["index.select"][0]
                for op in g["kv.selected"]:
                    assert (
                        op["decision_ref"] == [r, s, layer]
                        and op["source"] == data["kv_source"]
                    )
                    assert op["version"] == data["kv_valid"]
                    assert (
                        len(data["selected_kv"]) == len(set(data["selected_kv"])) == 8
                    )
                    assert all(0 <= k < op["version"] for k in data["selected_kv"])
                    wr = latest[op["source"]]
                    assert wr["version"] == op["version"]
                    precedes(wr, op)
                    assert index["id"] in op["deps"]
                    precedes(index, op)
                    counts["versioned_gathers"] += 1
    return {
        "passed": True,
        "batch_size": decisions["batch_size"],
        "steps": decisions["decode_steps"],
        "checks": dict(counts),
        "retained_timed_intervals": len(trace),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    result = verify(args.output)
    (args.output / "decision_visibility.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(result)
