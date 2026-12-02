# TEMP tag lifetime across static vector stages

Observed with a native FP32 TROWSUM of 128 nonuniform values: the first
subtree passes, but the next subtree reads a newer producer from the same
16-entry TEMP slot. The instruction retires with an incorrect sum. Capturing
the destination scratch cells isolates the first discrepancy to the subtree's
first merge, whose operand slot was evicted between issue and SRC_SEL.

The static pipeline records a TEMP index at issue and consumes it six stages
later. FIFO allocation can replace one entry per cycle. A tag in the next six
victim slots therefore uses the existing CELL read path and bank arbitration.
Those oldest entries have passed WB; their architectural CELL is visible.
This conservative admission rule keeps the fixed pipeline, finite TEMP depth,
and ordinary CELL costs. It neither copies future values nor adds a synthetic
wait. SRC_SEL asserts that a TEMP-selected tag still names its source address.
The rule applies to the ordinary static INT/FMA issue path; LNEXP's separate
fill/capture path requires its own coverage and is not claimed by this gate.

Validation conditions: one real core, FP32, native TLOAD M32 -> TROWSUM ->
TSTORE, 128 nonzero unequal terms, independent FP64 accumulated oracle and
four-ULP bound fixed before running. Follow with the attention graph, whose
128-position softmax reduction exposed this defect. All external requests
use the persistent WSE backend and must drain.
