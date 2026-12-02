"""Score batch replay against an independent native reference summary and trace."""

import argparse
import json
from pathlib import Path
import re
from statistics import median


def read(path):
    return json.loads(path.read_text())


def error(predicted, reference):
    return {
        "candidate_ticks": predicted,
        "reference_ticks": reference,
        "signed_error": predicted / reference - 1,
    }


def layer_checkpoints(bundle, events, candidate_ticks):
    names = {}
    engram = {}
    layer_output = re.compile(r"request(\d+)_(?:step(\d+)_)?layer(\d+)_layer_output")
    engram_boundary = re.compile(
        r"request(\d+)_step(\d+)_layer(\d+)_eg_(hash_products|engram_output)"
    )
    for op in read(bundle / "workload.json")["operations"]:
        match = layer_output.fullmatch(op["output"])
        if match:
            request, step, layer = match.groups()
            names[op["op_index"]] = (int(request), int(step or 0), int(layer))
        marker = engram_boundary.fullmatch(op["output"])
        if marker:
            request, step, layer, side = marker.groups()
            engram.setdefault((int(request), int(step), int(layer)), {})[side] = op[
                "op_index"
            ]
    selected = names.keys() | {op for pair in engram.values() for op in pair.values()}
    observed = {}
    with events.open("rb") as stream:
        for raw in stream:
            if not raw.startswith(b'{"kind":"op_complete",'):
                continue
            row = json.loads(raw)
            index = row["op_index"]
            if index in selected:
                observed[index] = row["tick"]
    if observed.keys() != selected:
        raise ValueError("selected checkpoints missing from reference trace")
    previous = {}
    results = []
    for index, (request, step, layer) in sorted(names.items(), key=lambda x: x[1]):
        end = candidate_ticks[str(index)], observed[index]
        prior = previous.get((request, step), (0, 0))
        results.append(
            {
                "request": request,
                "step": step,
                "layer": layer,
                "op_index": index,
                "from_start": error(*end),
                "since_previous_layer": error(end[0] - prior[0], end[1] - prior[1]),
            }
        )
        previous[request, step] = end
    engram_results = []
    for (request, step, layer), pair in sorted(engram.items()):
        start, end = pair["hash_products"], pair["engram_output"]
        engram_results.append(
            {
                "request": request,
                "step": step,
                "layer": layer,
                **error(
                    candidate_ticks[str(end)] - candidate_ticks[str(start)],
                    observed[end] - observed[start],
                ),
            }
        )
    return results, engram_results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--bundle", type=Path)
    parser.add_argument("--events", type=Path)
    parser.add_argument("--latency", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (args.events is None) != (args.bundle is None):
        parser.error("supply both bundle and trace to check layer milestones")
    reference = read(args.reference)
    if not (
        reference["numeric_equal"]
        and reference["retired_blocks"] > 0
        and reference["drained"]
        and reference["stop_code"] == 0
        and reference["sent"] == reference["received"] > 0
    ):
        raise ValueError("unverified detailed reference")
    replay = read(args.replay / "replay.json")
    candidate = next(
        row
        for row in replay["measurements"]
        if row["sram_latency_ticks"] == args.latency
    )
    if not candidate["drained"]:
        raise ValueError("incomplete batch replay")
    estimate = error(candidate["model_ticks"], reference["model_ticks"])
    traffic = replay["traffic"]
    equal = {
        "transactions": traffic["transactions"] == reference["sent"],
        "network_wire_bytes": traffic["network_wire_bytes"] == reference["wire_bytes"],
        "network_payload_bytes": traffic["network_payload_bytes"]
        == reference["network_injected_payload_bytes"]
        == reference["network_delivered_payload_bytes"],
    }
    scores = {
        "condition": "Native numeric completion vs untimed frozen request replay; "
        "replayed output decisions are validated by the native producer.",
        "sram_latency_ticks": args.latency,
        "reference": str(args.reference),
        "replay": str(args.replay),
        "traffic_matches": equal,
        "traffic_reference": {
            "transactions": reference["sent"],
            "network_wire_bytes": reference["wire_bytes"],
            "network_payload_bytes": reference["network_injected_payload_bytes"],
        },
        "traffic_replay": traffic,
        "end_to_end": estimate,
        "same_demand_under_ten_percent": all(equal.values())
        and abs(estimate["signed_error"]) < 0.1,
    }
    if args.events:
        if not all(equal.values()):
            raise ValueError("layer accuracy scoring requires matched demand")
        checkpoints, engram = layer_checkpoints(
            args.bundle,
            args.events,
            read(args.replay / f"completion-{args.latency}.json"),
        )
        classes = {}
        if checkpoints:
            for tag in ("from_start", "since_previous_layer"):
                errors = [abs(row[tag]["signed_error"]) for row in checkpoints]
                classes[tag] = {
                    "max_abs": max(errors),
                    "median_abs": median(errors),
                    "under_ten_percent": sum(x < 0.1 for x in errors),
                }
        scores.update(
            layer_checkpoints=checkpoints,
            layer_error_statistics=classes,
            engram_intervals=engram,
        )
    args.output.write_text(json.dumps(scores, indent=2) + "\n")
    print(json.dumps({k: v for k, v in scores.items() if k != "layer_checkpoints"}))


if __name__ == "__main__":
    main()
