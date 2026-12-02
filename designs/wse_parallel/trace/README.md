# Trace and run-bundle contracts

Three independently reusable artifact classes are kept separate:

| Class | Files | Authority |
| --- | --- | --- |
| Workload | `workload.json`, `origin/core0/ir.py`, `schedule.tsv`, `decision.json` | Actual PyPTO IR and a declared functional-decision replay; no predicted duration |
| Executable | `coreN/kernel.elf`, `instructions.json`, native `disassembly.txt` | IR-driven BlockISA lowering, native SSM decoder, file hashes |
| Timed execution | `execution.events.jsonl`, `execution.summary.json`, selected `ssm.coreN.swimlane.json` | Real core execution, persistent WSE resources, accepted requests and completed responses |

The original `probe.schema.json` only describes the initial GEMM probe. The current graph contract is `wse-ir-graph-diagnostic-1`. EP8 derivatives use `wse-layer-ep8-diagnostic-2`, or `wse-layer-ep8-tp-diagnostic-2` for TP2. Version 2 adds physical tensor `placement_segments` resolved against `regions.tsv`; each segment declares address, storage bytes, tier, router, card, die and SRAM core. `origin_storage` retains the pre-partition address-space classification. Zero-byte fused predicates explicitly have no physical segments. Version 1 bundles remain readable as historical evidence; their tensor storage field is the origin classification, and their physical placement is in `regions.tsv`.

`kernels/validate_graph.py` checks the original graph, hashes, ELF extent and instruction encodings, explicit precision, storage bounds, dependencies and supported operations. `kernels/validate_partition.py` additionally checks every real core image, the native schedule, physical placement and finite capacity. Both reject overlap with the reserved MMIO interval `[0x10000000,0x10010000)`. Diagnostic scope and reduced dimensions remain explicit in `decision.json`; successful validation does not certify the target checkpoint.

`generated_memory.tsv` optionally declares immutable synthetic ranges as `address bytes seed generator-kind`. The graph repeats each range's kind, seed, dtype and extent; the validator checks both descriptions and their hashes. The native EP8 loader generates unmodified bytes on demand and commits timed writes to 4 KiB pages. Reads do not materialize whole tensors. Supported versioned generators are listed in `kernels/generated_input.py` and `cosim/paged_storage.hpp`. The non-hierarchical probe explicitly rejects generated input; it must not silently read zero instead. `execution.storage.json` reports host materialization separately from physical device allocations.

An explicit `observations` selection bounds post-drain tensor dumps to 64 MB per selected tensor. It changes only final diagnostic snapshots; all model operations and timed memory requests still execute. Unselected tensors are not reported as numerically checked. The final result and producer-time decision checks retain their separate validation contracts.

With `sram_placement=card-pool`, complete allocations that exceed an active core's 90 MB external budget can reside in another physical core's SRAM on the same card. Each destination retains its own 100 MB capacity and 1 TB/s port; remote accesses use the actual NoC. `memory_only_core_routers` identifies storage owners without instantiated SSM compute. The default `assigned-core` policy instead spills these allocations to HBM. This policy does not introduce extra compute cores or free cross-core accesses.

New native builds include a `.build.json` sidecar with binary/archive hashes, compiler dependency files and generated SSM configuration inputs. `run_decode.py` checks its binary hash before launch and freezes it as `native_build.json`; `execution.core_config.json` records the overrides actually passed to every core. The separate launch-time source snapshot is explicitly not proof of which sources built an older executable.

## Identity and causality

Operation IDs are deterministic `kernel:N` IDs assigned in PyPTO IR order. Partitioning preserves them and adds one-based `op_index`; instructions retain `op_id` and absolute PC ranges. A physical core instance is identified independently of its card: TP1 maps instance `i` to card `i`, while TP2 maps instance `i` to card `i//2`, local core `i%2`. `core_routes.tsv` and `decision.core_routers` state the actual router mapping. One SSM instance represents one WSE core.

Transactions are identified by `(src_id, txn_id)`; H/V ports are not identity fields. Network flow IDs are globally ordered submission IDs. Each workload launch uses a real SYS block and timed scalar WDAT/WRSP doorbell. `op_release` requires all data and control producers to have completed. TP2 selected-expert operations explicitly depend on the checked routing producer, including early weight views on the second core.

The replay contains CPU-reference choices, but the coupled engine compares device-produced integer/rank decisions at the declared producer completion and only then releases consumers. Unrolled finite decode steps carry actual device token, KV, SWA and compressor values through SSA dependencies. They are not a cyclic DAG or host-injected fixed-token sequence. `tests/reduced_decode_pipeline.py` and `batched_decode_pipeline.py` generate those programs; their full runs are acceptance gates still in progress.

`stream_verify.py` checks every timed event, dependency, transaction identity, memory reservation, physical address owner, link budget, clock edge, decision checkpoint and final drain. It does not sample events for verification. Per-source live transactions are bounded at 16. HBM reservations share the 10 TB/s card budget. Native speculation is bounded by a legal direct self-branch after the finisher; the adapter rejects any runtime address outside declared allocation.

## Physical time and visibility

All raw timestamps are integer ticks: one tick is `1/66 ns`, a core cycle is 40 ticks, and a NoC cycle is 33 ticks. Perfetto `ts/dur` use microseconds (`tick/66000`); original integer ticks and native core cycles are retained. All currently instantiated cores start at global tick zero.

`request` records SoC acceptance. `sram_queued` / `hbm_queued` record arrival and the reserved service start. `*_complete` records data commit/availability; `response` is actual core receipt. Service end can precede response delivery or dependency release. Link slices come from native flit-service events, one 64-byte wire flit per 33 ticks and directional lane. Operation and core lifecycle intervals include waits and are not execution-unit busy time.

`state_events.py` joins actual data/scale producer completions into KV availability points with request, source, position, ratio, valid length, ring position, version, address and bytes. In-place old packed SWA versions are checked at their producer completion; final memory contains the newest version.

## Views and capture limits

`trace_report.py` generates offline HTML, Perfetto JSON, SVG and PNG from the same events. HTML supports zoom, pan, filtering by request/step/layer/card/core or transaction, and resource folding. Dependency flows include explicit routing control dependencies. SVG/PNG time bins mean that at least one captured event intersects the bin; they are not a utilization estimate.

The static overview groups detailed core and link lanes by card and resource. Its bars are unions of captured occupancy, not summed busy time. `render_manifest.json.overview_grouping` preserves the contributing lane names; HTML and Perfetto retain their individual events and identities.

Large runs retain all operation intervals but can select a memory/network request window, retaining those transactions through response. Native CUBE/VEC/SPE/TLSU details are included only when actually captured by the per-instance SSM trace sink. `render_manifest.json` records files, hashes and capture windows. Grey outside a detail window means uncollected data, not idle. An empty native file list means no native micro-event capture in that run.

## Large export storage

The generated straight-line model source can use `frontend/streaming_parser.py`.
It feeds statement ASTs to the pinned PyPTO `ASTParser` and IR builder; it does
not synthesize workload JSON. The full E384 source-layer control test compares
this path with `pl.parse_program` and requires identical IR, ELF and mapping.

Instruction maps remain JSON arrays. `artifact_io.py` reads both historical
pretty arrays and compact arrays incrementally; native code generation spools
metadata to a temporary file. Relocation adjusts recorded PCs and preserves
instruction words. Each `wse-core-ir-map-1` graph contains only its own operations,
entry PC and a hash-checked relative reference to the complete origin graph.
Immutable source/IR/initializer files may share filesystem hard links in a local
bundle. Every named file remains independently hashed; copying a bundle to a
filesystem without hard-link preservation is valid.

`run_decode.py export --origin-bundle PATH` resumes a decode40 partition from a
complete validated frontend bundle. Batch, context, steps, seed, TP, SRAM policy,
expert count and precision must match its decision metadata. It does not resume
an incomplete device execution or skip any device operations.
