# Dependency-wait event model

The user approved approximate event timing on 2026-11-30. First replace repeated
whole-core polling during serialized launch dependency waits, the dominant
opportunity observed in the 16-core single-layer profile.

Model source: kernels/tile_codegen.py::Program.gate. An older SYS barrier drains
older writes, then the doorbell SYS block holds younger allocation until WRSP.
A core may sleep only when its sole external transaction is that wait doorbell,
the SoC has actually reported dependency_wait_begin, and no response is available.
Its wait cost is determined dynamically by producer completion, memory admission,
and response delivery in the persistent WSE model. Wake at the next core edge
following response visibility. All other cores and network events continue.

Approximation: internal idle pipeline state and arbitration phase freeze during
sleep. Functional architectural state is retained. Native executed core cycles
exclude sleep; elapsed global ticks and separately recorded skipped cycles include
it. Internal per-cycle PMU and native per-core swimlane are outside this mode's
validated coverage. System trace uses physical global ticks throughout.

`cost-event` is opt-in. Sleep slices carry core ID and begin/end ticks, and
scheduler counters report skipped core edges. Gate operation and transaction
events retain original producers. Verification must compare tensor outputs,
retirement counts, operation coverage, dependency order and transaction drain,
and report physical model-time error against cycle mode. Model-time and host-time
improvement are separate metrics.

TileSim reference checkout: /Users/bo/Desktop/work/tilesim,
0eb85b22d98e0ad32b51bea3869aed95e0407f10, origin git@github.com:tilesim/tilesim.git.
Read core/backend/evaluation/copy_overlap.py and evaluator.py for dependency and
resource readiness scheduling, core/arch/performance/cube.py for configured work,
startup and tail costs. No Ascend hardware cycle constants are imported into WSE.
Remote GitHub/API access returned 404; the local checkout supplies the reference.
