#!/usr/bin/env python3
"""Complete layer0 with BF16 mHC boundaries, quantized attention/MoE and SWA.

Seed1017, hidden/intermediate32, E16/top6, EP8/TP2, context127. Router decisions
come from the independent functional run and are checked after device production.
BF16 hidden and packed SWA bytes are exact; FP32 mHC coefficients use2e-5 abs/rel.
This is a reduced full-layer gate, not 40-layer/full-shape acceptance.
"""

import argparse
import json
from pathlib import Path
import subprocess
import numpy as np
from pypto import language as pl
from packed_kv_pipeline import Source, GraphLowering
from checkpoint_layer_graph import append_layer
from checkpoint_attention_pipeline import functional_case as attention_case
from quant_graph import cast
from quant_pipeline import oracle as convert, packed_oracle
from mhc_pipeline import reference_mixes, reference_post
from moe_pipeline import moe_inputs
from quant_moe_pipeline import quantized_case
from partition_graph import export
from artifact_io import digest


def functional_case():
    rng = np.random.default_rng(1018)
    def values(shape):
        return rng.integers(-7, 8, shape).astype(np.float32)/32
    residual = convert(values((4,32)), "BF16")
    pre = np.array([[0.25,0.5,0.75,0.375]],np.float32)
    mixes = {name+"_"+suffix:value for name in ("hc_attn","hc_ffn") for suffix,value in (("fn",values((128,24))), ("base",values((1,24))), ("scale",np.array([[0.25,0.5,0.125]],np.float32)))}
    apre,apost,acomb=reference_mixes(residual,mixes["hc_attn_fn"],mixes["hc_attn_base"],mixes["hc_attn_scale"])
    def mm(a,b):
        return (a.astype(np.float64) @ b.astype(np.float64)).astype(np.float32)
    x=convert(mm(pre,residual),"BF16")
    shape,data,attention,oracle=attention_case(x_override=x)
    after=convert(reference_post(attention,residual,apost,acomb),"BF16")
    fpre,fpost,fcomb=reference_mixes(after,mixes["hc_ffn_fn"],mixes["hc_ffn_base"],mixes["hc_ffn_scale"])
    collapsed=convert(mm(apre,after),"BF16")
    v=collapsed.astype(np.float64)
    normalized=convert((v/np.sqrt(np.mean(v*v,axis=-1,keepdims=True)+1e-20)).astype(np.float32),"BF16")
    md,moe,experts,margin=quantized_case(moe_inputs(1019,normalized))
    hidden=convert(reference_post(moe["moe_output"],after,fpost,fcomb),"BF16")
    data.update({k:v for k,v in md.items() if k!="x"})
    data.update(mixes)
    data.update(residual=packed_oracle(residual,"BF16"),pre_mix=pre,ffn_gamma=np.ones((1,32),np.float32))
    oracle.update(layer_hidden=hidden,router_ranks=moe["router_ranks"])
    return shape,data,np.concatenate([hidden.reshape(1,-1),fpre],axis=1),oracle,experts,margin


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ssm", type=Path, required=True)
    p.add_argument("--binary", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    shape, data, expected, oracle, experts, margin = functional_case()
    s = Source(tensor_parallel=2)
    s.param("residual", (4, 32), "BF16")
    s.param("pre_mix", (1, 4))
    x = cast(s, "residual_fp32", "residual", "FP32")
    hidden, pre = append_layer(s, shape, 127, x, "pre_mix", experts)
    flat = s.op("hidden_flat", f"pl.reshape({hidden}, [1, 128])", (1,128))
    output = s.constant("output_buffer", (1,132), [[0.0]*132])
    output = s.op("output_hidden", f"pl.assemble({output}, {flat}, [0, 0])", (1,132))
    result = s.op("output", f"pl.assemble({output}, {pre}, [0, 128])", (1,132))
    source = s.render(result, "CheckpointLayer")
    data.update({k: np.array(v, np.float32) for k, v in s.constants.items()})
    origin = a.output / "frontend/bundle"
    core = origin / "core0"
    GraphLowering(
        pl.parse_program(source),
        a.ssm,
        data,
        core,
        code_start=128 << 20,
        backing_bytes=256 << 20,
        observations=oracle,
    ).lower()
    (core / "source.py").write_text(source)
    (core / "expected.bin").write_bytes(expected.tobytes())
    (origin / "backing_bytes.txt").write_text(str(256 << 20) + "\n")
    (origin / "runtime.txt").write_text(
        "scope checkpoint_layer0\nmax_cycles 10000000\ntick_limit 400000001\nabsolute_tolerance 0.00002\nrelative_tolerance 0.00002\n"
    )
    np.savez(origin / "oracle.npz", **oracle)
    (origin / "decision.json").write_text(
        json.dumps(
            {
                "precision": "mixed diagnostic",
                "model_acceptance": False,
                "seed": 1017,
                "sram_placement": "card-pool",
                "intra_card_tp": 2,
                "experts": experts,
                "router_margin": margin,
                "device_decision_checks": [
                    {
                        "tensor": k,
                        "producer": "routing_weights" if k=="router_ranks" else k,
                        "dtype": "|u1" if k.startswith("cache_") else "<f4",
                    }
                    for k in oracle
                ],
            }
        )
    )
    (origin / "hashes.json").write_text(
        json.dumps(
            {
                str(p.relative_to(origin)): digest(p)
                for p in origin.rglob("*")
                if p.is_file()
            }
        )
    )
    export(origin, a.output / "bundle", a.ssm)
    command = [
        str(a.binary),
        str(a.output / "bundle"),
        str(a.output / "execution"),
        "660",
        "1",
        "16",
    ]
    with (a.output / "run.log").open("w") as log:
        status = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
    output = a.output / "execution.core0.output.bin"
    passed = (
        status.returncode == 0
        and output.exists()
        and np.allclose(np.frombuffer(output.read_bytes(),np.float32).reshape(expected.shape), expected, atol=2e-5,rtol=2e-5)
        and (a.output / "execution.core0.tensor_layer_hidden.bin").read_bytes() == oracle["layer_hidden"].tobytes()
    )
    report = {
        "passed": passed,
        "argv": command,
        "shape": shape.__dict__,
        "seed": 1017,
        "position": 127,
        "hidden_tolerance": 0,
        "coefficient_tolerance": {"absolute":2e-5,"relative":2e-5},
        "condition": __doc__,
    }
    (a.output / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
