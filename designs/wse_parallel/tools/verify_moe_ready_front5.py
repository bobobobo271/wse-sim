"""Verify the fixed-work MoE comparison and summarize phase/compute activity."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
from statistics import median


PHASES = ("Attention ready-to-complete", "MoE ready-to-complete")


def check_phases(report):
    phases = report["phase_events"]
    assert Counter((p["layer"], p["card"], p["name"]) for p in phases) == {
        (layer, card, phase): 1
        for layer in range(5) for card in range(64) for phase in PHASES
    }
    previous = 0
    for row in report["layers"]:
        layer, end = row["layer"], row["end_tick"]
        parts = [p for p in phases if p["layer"] == layer]
        assert end == max(p["complete_tick"] for p in parts)
        clocks = {phase: [p for p in parts if p["name"] == phase] for phase in PHASES}
        assert all(a["card"] == m["card"] and a["complete_tick"] == m["ready_tick"]
                   for a,m in zip(*(sorted(clocks[p], key=lambda r: r["card"]) for p in PHASES)))
        yield {
            "layer": layer, "increment_ms": (end-previous)/66e6, "elapsed_ms": end/66e6,
            "last_card": max(parts, key=lambda p:p["complete_tick"])["card"],
            "phase_median_ms": {name:median(p["complete_tick"]-p["ready_tick"] for p in values)/66e6
                                for name,values in clocks.items()},
        }
        previous = end


def check_capture(run, report_file, phases):
    d = run/"front5_resource_capture"
    meta = json.loads((d/"manifest.json").read_text())
    assert meta["reference_sha256"] == hashlib.sha256(report_file.read_bytes()).hexdigest()
    paths, ops = meta["paths"], meta["ops"]
    card0_hw = {
        i:name.rsplit("/",1)[1] for i,name in enumerate(paths)
        if name.startswith("System/Cards/Card 0/Die ") and "/Core " in name
        and name.endswith(("/Cube","/Vec")) and "/PE " not in name
    }
    for layer, rows in enumerate(meta["layer_events"]):
        limits = next(p for p in phases if p["layer"] == layer and p["card"] == 0 and p["name"] == PHASES[1])
        start, end = limits["ready_tick"], limits["complete_tick"]
        busy, counts = Counter(), Counter()
        with gzip.open(d/f"layer_{layer}.jsonl.gz","rt") as stream:
            seen = 0
            for line in stream:
                path, a, b, ready, op, event, nbytes, work, deps = json.loads(line)
                assert 0 <= ready <= a < b
                seen += 1
                if path in card0_hw and a < end and b > start:
                    busy[card0_hw[path]] += min(end,b)-max(start,a)
                if paths[path] == "System/Cards/Card 0/Die 0/Core 0/Vec" and ops[op] == "moe.weighted_combine":
                    counts["combine_vec_ops"] += 1
        assert seen == rows
        yield {
            "layer":layer,"captured_events":seen,"card0_core0_combine_tiles":counts["combine_vec_ops"],
            "card0_moe_compute_utilization":{
                unit:busy[unit]/((end-start)*136) for unit in ("Cube","Vec")
            },
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before",type=Path)
    parser.add_argument("after",type=Path)
    args = parser.parse_args()
    files = [d/"summary.json" for d in (args.before,args.after)]
    before,after = [json.loads(p.read_text()) for p in files]
    assert before["reference_sha256"] == after["reference_sha256"]
    assert before["hardware"] == {k:v for k,v in after["hardware"].items()
                                 if k not in ("combine_tile_rows","return_ready_order")}
    assert before["memory"] == after["memory"]
    for r in (before,after):
        assert r["all_services_drained"] and (r["batch_total"],r["b_per_rank"]) == (4096,64)
        assert r["pipeline"]["contribution_rows"] == 64*256*6*5
    for op in ("moe.weighted_combine", "mHC.ffn_post"):
        for key in ("FLOPs","logical_bytes"):
            assert before["workload_ledger"][op][key] == after["workload_ledger"][op][key]
    assert before["communication"]["network_payload_bytes"] == after["communication"]["network_payload_bytes"]
    data = {}
    for label,directory,r,file in zip(("baseline","candidate"),(args.before,args.after),(before,after),files):
        phases = list(check_phases(r))
        capture = list(check_capture(directory,file,r["phase_events"]))
        data[label] = {"model_ms":r["model_ticks"]/66e6, "host_seconds":r["host_seconds"],
                       "layers":[{**p,**c} for p,c in zip(phases,capture)]}
    assert all(r["card0_core0_combine_tiles"] == 1 for r in data["baseline"]["layers"])
    assert all(r["card0_core0_combine_tiles"] == 256//after["hardware"]["combine_tile_rows"]
               for r in data["candidate"]["layers"])
    data["fraction_latency_saved"] = 1-data["candidate"]["model_ms"]/data["baseline"]["model_ms"]
    data["candidate_pipeline"] = {k:v for k,v in after["pipeline"].items() if k!="lease_samples"}
    result = json.dumps(data,indent=2)+"\n"
    (args.after/"verification.json").write_text(result)
    print(result,end="")


if __name__ == "__main__":
    main()
