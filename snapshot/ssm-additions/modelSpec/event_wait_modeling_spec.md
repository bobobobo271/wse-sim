# Fixed-latency wait event modeling spec

Modeling source: LinxISA/SuperScalarModel e3e9511f3f875a55af245ca791b9a2be5a93d0c6, TimingSim/pe/vec/VecPipe.h::Push/Advance/HasCompleted/PopCompleted and VecTop::Write2DstBuffer. This is a host scheduling optimization of that existing model, not new hardware latency or an ISA change.

## Ownership and state
VecPipe owns per-uop readyAdvance deadlines, a local advancement ordinal, and cached earliest deadline. The ordinal counts calls to the existing advancement boundary, not core cycle; this preserves the existing completion-before-advance ordering. Push uses ordinal+(latency-1), retaining curCycle+latency for trace. No functional computation, source acquisition, issue bandwidth, capacity or retirement moves into this class.

## Interface and phase
Advance(n=1) advances n ordinal steps in O(1). An event-driven owner may pass n>1 only up to the earliest deadline and only when no intermediate input/flush/output-capacity change occurs. NextAdvance returns the distance to the earliest completion (0 if ready, UINT64_MAX if empty). Existing VecTop remains a one-step caller in this stage. The optimization makes its Advance and no-completion checks constant-time; it does not yet sleep VecTop or the whole core.

## Backpressure and lifetime
Completed uops retain their slots. Pop preserves insertion order among completed entries; mixed latencies may finish out of order. Existing re-Push on destination-full retains its original full-latency restart. Flush removes the same stid/ROB range and recomputes the deadline. Reset through object replacement resets all deadlines. No process-global state.

## Observability
Existing PipeView EXEC begin/end, SwimLane slices and resource PMU retain their original producers and times. No simulated stall is removed or reclassified. The unit experiment reports advancement-call counts, model advancement ordinal and host wall time separately. Check formula: timestamp at each pop and order equal the original decrement implementation; capacity includes due-but-not-popped entries.

## Validation and bring-up
First build a native component case against an archived exact original header and the changed header. Fixed 16-slot workload, mixed latencies, finite retention before drain, nonempty payload identity; compare pop times/order/checksum and issue capacity. Measure alternating old/new/batched samples with warmup. Then rebuild the real gfsim_core consumer and compare a frozen nonzero coupled ELF's full canonical events, numerical outputs and retirement summaries to the pre-change binary. Existing full decode processes remain paused and retain their executable mappings.

No speedup claim before measured results. Whole-core quiescence, static VEC, CUBE and generic SimQueue remain separate stages.

## Stage 3: shared execution wait
Modeling source: TimingSim/pe/vec/shared/SharedPipe.h and SharedExecUnit.cpp::Work/Xfer. SharedPipe uses ordinal+internalLatency (not VecPipe's latency-1). The existing three outer handoff cycles are still subtracted only for sharedLatencyIncludesHandoffs requests. Legacy requests keep SetLatency fallback. CompleteCycle remains observational only. Peek/Drop preserve first-completed insertion order and head-of-line blocking when the target bank is full; no reordering or implicit slot release. Existing SharedExecUnit still calls Advance(1), so this stage has no whole-core time jump. Reset through object replacement resets deadlines. Tests cover both latency modes, mixed PE identities, due-but-retained entries, Pop and Peek/Drop, and arrivals during a wait.
