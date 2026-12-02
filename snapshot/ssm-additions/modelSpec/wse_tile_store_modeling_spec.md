# WSE external tile store completion

Source: `TimingSim/group/tlsu/L2/l2_bypq.cpp:EmitOneStore`,
`l2_top.cpp:Work`, `common_inc/wrapper/core_wrapper.cpp`. Baseline
e3e9511f3f875a55af245ca791b9a2be5a93d0c6.

The baseline completes TSTORE when its bytes enter the private SL2 data slot.
An external WSE consumer instead requires the authoritative external storage
to contain those bytes. Assumption A1: external CoreWrapper mode uses a
write-through store policy; standalone keeps its existing write-back policy.
This is a modeling choice, not a calibrated WSE cache specification.

L2 owns one bounded pending tile-store transaction. BYPQ retains its FIFO head
and payload staging until WRSP. At the existing bank-granted emit point it
offers one masked cacheline to the shared downstream request queue. The
CoreWrapper arbitrates it with fetch and load traffic. WSE applies the mask
at service completion and returns WRSP. L2 consumes that response during Work;
BYPQ then updates the private slot and releases its instruction beat. Queue
publication remains in Xfer. No PV store or separate duration is introduced.
Local transaction namespace 0xd0000000 is disjoint from BHU, neutral prior
(0xe...) and scalar (0xf...) IDs; CoreWrapper supplies external src/txn identity.
Reset with an outstanding write is rejected. Duplicate/wrong responses fail.

Counters: wse_tile_store_submitted, wse_tile_store_completed (transactions),
wse_tile_store_wait (failed emit attempts). completed <= submitted, and equal
at drain. Wait reason: wse_tile_store_wait. Native TLSU block slices end after
the actual completion; external request/service/response events belong to WSE.

Validation: nonzero FP32 4x4 by 4x8 PyPTO matmul, explicit TLOAD/TMATMUL/TSTORE,
byte-exact independent oracle, positive retirement, external masked writes,
no runtime PV writes and full drain. Repeat with only SRAM latency changed.

For external embedding, retiring the last thread's finisher stops new BlockIFU
fetch generation. Cache responses, accepted transactions and WSE service still
run to drain; the adapter reports HALT only after CoreWrapper is empty. This
closes a case where a completed TSTORE/finisher was followed indefinitely by
speculative instruction misses, keeping the external domain permanently busy.
