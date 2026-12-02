# Internal row-reduction dependencies in tile wakeup mode

At e3e9511, `VecTop::SplitOneUopFromSlot` marked a reduction tree's
intermediate CELL sources as tracked only when cross-block CELL scheduling
was enabled. With its default disabled, a 32-column nonzero reduction read
future intermediate values before their producers completed and returned
zero, despite retiring every uop. Whole-tile readiness applies to external
inputs; it says nothing about intermediate values produced within the block.

Track internal destination CELL sources unconditionally. Existing per-uop
SRC_SEL/TEMP and committed CELL wakeups retain their original timing and
resource arbitration. There is no new latency, host arithmetic or artificial
wait. Source tile readiness and split-group scheduling remain configured as
before. Test with four unequal nonzero FP32 rows of 32 columns, exact dyadic
sum/max oracle, native TLOAD M32 -> reduction -> TSTORE M32 -> external WRSP.
Both tree completion and output bytes must pass; retirement alone is not a
functional check.
