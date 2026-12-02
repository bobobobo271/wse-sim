# External scalar store retirement for WSE integration

Scope: opt-in through existing core.soc_enable and CoreWrapper. Source evidence:
SPEROB::commit at e3e9511 records scalar bytes in committedScalarStores but does
not emit data-bearing external WDAT. CoreWrapper already implements bounded
WDAT/WRSP with (src_id, txn_id), masks and shared ready/valid queues.

A completed scalar store at the ROB head submits address, physical source data
and width to CoreWrapper exactly once. The wrapper shares its existing eight
transaction slots, ports and arbitration with fetch/TLSU traffic. One pending
store per hardware thread is keyed by instruction PC; ROB ordering prevents
reuse until its WRSP is delivered. ROB retirement waits for that response, which
means the external SoC has already applied the bytes. Standalone mode retains
its original path. This serializes external scalar store retirement; there is
no added constant external-memory latency or host-computed result.

States: absent -> request/waiting/received (existing wrapper states) -> completed
acknowledgement -> ROB retire. The sole core driver calls both phases; no host
concurrency within an instance. Reset requires all maps and queues drained.
Stalls: scalar_store_external_wait counts commit attempts awaiting a slot or
WRSP. Counters scalar_store_submitted and scalar_store_completed count stores;
completed <= submitted; at successful termination they must be equal.
Existing wrapper Trace(request,false/true) exposes native TLSU swimlane points;
these are request/response points, not a fabricated memory-service interval.
External WSE event records own queued/service/response intervals.

Validation: PyPTO FP32 matmul lowered to actual LWI/FMUL/FADD/SWI; nonzero dyadic
inputs, exact output bytes, positive ROB/BlockROB retire counts. Hold all inputs,
clocks, network and kernel bytes fixed and vary only external service latency.
This probe covers scalar stores, not the entire ISA or a complete decoder.

Multi-instance response selection: AcceptSocRsp initializes src_id to coreId_
before querying and receiving a response. The previous default-zero query left
all nonzero-core responses unconsumed when endpoints shared one soc_intf.
The two-core probe uses identical local transaction numbering and distinct
input/code/output addresses, and checks both numerical outputs and full drain.
