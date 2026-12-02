# CELL transport through real SL2

Source: `isa/ISACommon/CubeCell.h:CubeCellPayloadIndex`,
`TimingSim/common/ModelCommon/TileLsuArg.cpp`,
`TimingSim/frontend/tlsu/TlsuFrontend.cpp:BuildInstReq` at e3e9511.
The frontend validated CELL dimensions but dropped the conversion selector
before the SL2 instruction buffer. Thus the AGU moved a dense rectangle into
a CELL descriptor without arranging its bytes. A load/store roundtrip alone
hid the defect; a nonzero CUBE matmul exposed it.

Carry the selector to the instruction buffer. That boundary derives a bounded
dense-byte to CELL-byte permutation from the existing ISA geometry helpers.
The AGU applies this byte permutation to its ordinary transfer plan, coalesces
by actual cacheline and tile beat, and regenerates beat completion markers.
No host arithmetic, extra latency constant, or bypass of cache/bank/queue
arbitration is introduced. Only mapped bytes are written in touched load
beats: enabling whole-beat pad fill independently in the cache-hit and
cache-miss paths erased each other's valid fragments in a mixed hit/miss
CELL. Untouched padding cells remain outside the valid operand
rectangle. Byte-aligned FP32/BF16/FP8 and even-column packed FP4 are covered;
split-word M32 b64 is explicitly rejected pending a separate byte-plane map.

Observability uses existing TLSU request/beat/complete events and counters;
the external trace counts actual repeated cacheline/beat transactions.
Checks: map is in range and injective, mapped valid bytes are conserved,
load/store roundtrip and independent nonzero matmul, with fixed seed/shape
and only external latency varied for the timing sensitivity test.

## CUBE right operand follow-through

The canonical ISA requires a local right operand in KxN N8. TimingSim previously
read it with A/D's M16/M32 geometry. Detect N8 from the actual right descriptor,
issue bounded 128-byte CellReg reads for each N-fractal's intersecting cells,
and scatter only on their timed responses into the existing L0B MAC buffer.
Exact B-fractal reuse across M remains enabled. Cross-N batching is disabled
for N8: two N4 fractals may read the same N8 cell separately. This conservative
implementation accounts for both reads at the real port and retains native
queue, load completion, CUBE execution and retirement timing. It assumes the
configured CellReg read width is 128 bytes and rejects other widths. The
bit-level scatter also describes packed elements; dtype coverage is claimed
only for cases actually run. No host matmul or artificial duration is used.

CELL stores coalesce by destination GM cacheline; each return-map span retains
its physical source staging beat index. A store completion beat is one such
cacheline, with one last marker. Thus an N8/M16 rearrangement does not send a
separate masked external write for every intersection with a tile beat. The
existing bounded source staging supplies the bytes, and the cacheline waits
for every referenced source beat and the external WRSP before completion.
