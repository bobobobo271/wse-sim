"""Isolate layer-2 index placement and immutable prefix reuse on one card."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from comparison.scheduler import split
from fixed_ep64.hbm_workload import DirectHBMWorkload
from fixed_ep64.mapping import GROUPS, MAIN


ROW_COUNT = 32
MERGE_CORES = tuple(GROUPS[i%8][i//8] for i in range(ROW_COUNT))
LENGTH = 131072//2
PREFIX = 126976//2


class DistributedMerge(DirectHBMWorkload):
    def candidate_spool(self, card, size, deps):
        # One complete row per merge core. This fits in the existing per-core
        # index workspace without allocating another physical SRAM region.
        assert size%ROW_COUNT == 0 and size//ROW_COUNT <= self.h["core_workspace_bytes"]
        written = self.hbm_store(card, size, deps, "index.merge_workspace_write",
                                 [(c,split(size,len(MAIN),i)) for i,c in enumerate(MAIN)])
        return self.fetch_to(card, size, [written], "index.merge_workspace_read", MERGE_CORES)

    def stage(self, card, name, deps, flops, traffic, **kw):
        if name == "index.candidate_merge_topk":
            kw["cores"] = MERGE_CORES
        return super().stage(card, name, deps, flops, traffic, **kw)


class WidenedKeys(DirectHBMWorkload):
    reuse_prefix = False

    def stage(self, card, name, deps, flops, traffic, **kw):
        if name == "index.query_key_dequant":
            positions = traffic//68
            if self.reuse_prefix:
                # Layer 2 uses the same initial prefix for all requests. Its
                # private suffix and every query's scores remain independent.
                # Existing attention uses one bank on this source layer.
                rows, remainder = divmod(positions,LENGTH)
                assert not remainder
                private = rows*(LENGTH-PREFIX)
                positions = private+(PREFIX if self.s.context["query_tile"]==0 else 0)
                assert (PREFIX+private)*256//len(MAIN) <= self.h["core_workspace_bytes"]
                flops,traffic = positions*128*2,positions*68
            kw["output_bytes"] = positions*256
        elif name == "index.score":
            traffic = traffic//68*256
        return super().stage(card, name, deps, flops, traffic, **kw)


class SharedPrefix(WidenedKeys):
    reuse_prefix = True


def sample(kind, hardware, model, queries):
    w = kind(hardware,model,4096,True,"gap_backfill","expert_streaming")
    w.s.context = {"layer_id":2, "iteration_id":1}
    done = w.attention(0,w.s.join("fixture.initial",[]),2,queries,False)
    assert max(w.s.free.values()) <= done.end
    return {
        "query_rows":queries, "attention_ticks":done.end, "attention_ms":done.end/66e6,
        "ledger":dict(w.ledger), "hbm":dict(w.direct_hbm.stats),
        "sram_max_bytes_per_core":max(c["total"] for c in w.memory["per_core"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    assert not args.output.exists()
    hardware = json.loads(args.reference.read_text())["hardware"]
    model = json.loads((ROOT/"configs/comparison/model.json").read_text())
    baseline = sample(DirectHBMWorkload,hardware,model,32)
    spread = sample(DistributedMerge,hardware,model,32)
    assert baseline["ledger"] == spread["ledger"]
    original = sample(WidenedKeys,hardware,model,256)
    reuse = sample(SharedPrefix,hardware,model,256)
    combined = sample(DirectHBMWorkload,dict(hardware,index_prefix_merge=True),model,256)
    assert all(original["ledger"][name] == reuse["ledger"][name]
               for name in original["ledger"] if name != "index.query_key_dequant")
    assert reuse["ledger"] == combined["ledger"]
    for a,b in ((baseline,spread),(original,reuse),(reuse,combined)):
        assert all(a["hbm"][counter] == b["hbm"][counter] for counter in ("read_bytes","write_bytes"))
        assert a["sram_max_bytes_per_core"] == b["sram_max_bytes_per_core"]
    result = {"scope":"Card 0, layer 2, fixed EP64 resources; model timing",
              "merge_baseline":baseline, "merge_spread":spread,
              "wide_keys_baseline":original, "wide_keys_shared_prefix":reuse,
              "wide_keys_combined":combined}
    args.output.write_text(json.dumps(result,indent=2)+"\n")
    print({key:round(value["attention_ms"],6) for key,value in result.items() if key!="scope"})


if __name__ == "__main__":
    main()
