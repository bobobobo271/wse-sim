# Conservative event scheduling contract

Stage 1: WSE service and network wakeup (2026-11-30). Existing full decode runs stay paused.

The optional native probe argument `cycle|event` selects the baseline NoC-edge polling or event wakeup. Default remains `cycle`: equivalence passed, but the measured long-wait case did not show a host speedup. Both use unchanged SSM Work/Xfer, storage, network arbitration and timing parameters. The independent pinned GFSIM revision is unchanged.

`System::next_event_time()` reports the heap minimum without consuming work; UINT64_MAX means no autonomous event. `TimedSoc` wakes at the minimum of that event and a service deadline. Source injection always releases at the following NoC edge. Gates blocked by a producer remain stored; completing a producer wakes any earlier-key waiter on the following edge, preserving baseline map traversal. Response queue pressure retries on network progress, with committed data retained. Core requests may introduce a new earlier network deadline; the coordinator recomputes the minimum after every core edge.

No core cycles are skipped in this stage. The same edge ordering remains core Work, core Xfer, SoC Xfer (SoC Work empty). Network physical time and GFSIM execution steps remain separate. Observability: `.scheduler.json` records host call count and model ticks; canonical events, data and ordinary summaries must be unchanged. Busy/wait/service intervals come from the original events.

Validation: identical frozen nonzero PyPTO/ELF bundle, two core instances, workers=0, fixed service latency; warm each mode once, then alternate AB/BA across repeated samples. Require byte-identical timed events, outputs and summary before reporting wall time. A second dependency-bearing 8-core bundle checks wakeup causality. Report setup-inclusive host wall time separately from modeled time. No peak-derived durations, payload shortcuts or inferred numerical values.

## Fixed-latency SSM components

`patches/ssm-event-waits.patch` applies to the pinned full SSM tree, after the
existing external-memory patch. `tools/run_decode.py build` checks and applies
both patches and records their hashes. It does not change the pinned GFSIM tree.

VecPipe and SharedPipe now store local advancement deadlines and the minimum
pending deadline. Advancing and checking whether anything is due are O(1),
instead of decrementing/scanning all entries each cycle. Removal still preserves
original insertion order among completed entries. VecPipe uses latency-1 local
advances; SharedPipe uses internalLatency, retaining the outer handoff rules.
Slots remain occupied until consumed, including blocked completion entries.

`NextAdvance()` and `Advance(n)` allow a component owner to jump to the next
completion when there is no intervening arrival, flush or output-capacity change.
The component benchmark exercises this path. **The current VecTop and
SharedExecUnit owners still call Advance(1); the `event` mode does not sleep whole cores.**
The separate approximate `cost-event` mode now sleeps cores during serialized
launch dependency waits; see [cost_event.md](cost_event.md) for its contract.
The full-core comparison therefore measures the cheaper deadline representation,
not the component benchmark's jump mode. Functional computation remains in the
original SSM execution paths, at the original completion phases.

## Reproduction

From the repository root, set `SSM` to the pinned, patched full source tree. Use a
fresh output path for each run. Original headers can be obtained without changing
the working tree:

```bash
mkdir -p /tmp/wse-wait-baseline
git -C "$SSM" show e3e9511f3f875a55af245ca791b9a2be5a93d0c6:TimingSim/pe/vec/VecPipe.h > /tmp/wse-wait-baseline/VecPipe.h
git -C "$SSM" show e3e9511f3f875a55af245ca791b9a2be5a93d0c6:TimingSim/pe/vec/shared/SharedPipe.h > /tmp/wse-wait-baseline/SharedPipe.h
python3 designs/wse_parallel/tests/wait_speed.py \
  --ssm "$SSM" \
  --source designs/wse_parallel/tests/vec_wait_event.cpp \
  --baseline-header /tmp/wse-wait-baseline/VecPipe.h \
  --candidate-header "$SSM/TimingSim/pe/vec/VecPipe.h" \
  --output outputs/vec-wait-speed
```

For SharedPipe substitute `shared_wait_event.cpp`, `SharedPipe.h`, and
`$SSM/TimingSim/pe/vec/shared/SharedPipe.h`. The harness uses the configured SSM
compiler and full link closure; build the real `gfsim_core` first. Component
payload identities and completion timestamps must match before timing is accepted.

For coupled A/B comparison, use `tests/event_speed.py --baseline-binary OLD
--binary NEW --bundle FROZEN_BUNDLE --cores N --scheduler event --workers 0
--output FRESH_DIRECTORY`. Omitting `--baseline-binary` compares `cycle` and
`event` scheduling in one binary. The canonical event file, output tensors and
retirement summary must match byte-for-byte. A single ratio of medians is not
sufficient evidence of a stable gain; inspect each paired sample as well.

`run_decode.py simulate --scheduler event` passes the native event mode through.
The default `cycle` invocation retains compatibility with earlier native binaries.
See `../event_acceleration.zh.md` for measured conditions and limits.
