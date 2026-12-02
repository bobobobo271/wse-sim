# WSE packed TCVT ratio coverage

The hardware operand contract admits FP32/FP4 and FP32/FP8 conversion pairs.
TimingSim must execute their complete packed bit widths, including narrowing
8:1 and widening 1:4/1:8. The previous timed split only selected its explicit
chain for narrowing 2/4 and widening 2; other admitted ratios repeated or lost
values in the diagnostic roundtrip. This is a functional split defect, not a
request to adjust conversion latency to a performance target.

Use the existing source-CELL narrowing chain for ratios 2, 4, 8. Each source
CELL consumes the configured conversion issue bandwidth and an actual partial
read/write dependency. Increase the per-destination visible-write sequence to
three bits, saturating at 7, so the eighth source CELL can issue. Only the final
chain write publishes the destination ready signal. The byte map and FP4
round-to-nearest-even conversion remain the existing ComputeTcvt implementation.

For widening ratios 2, 4, 8, use one destination-CELL uop per output CELL. Uop i
reads source CELL floor(i/ratio) and selects logical column group i modulo ratio.
Each read, compute, write and queue action follows the existing timed path.
Equal-width byte-addressable formats use the existing per-element converter,
instead of copying raw bits. Previously FP32 54.0 became INT32 0x42580000;
using it as an embedding index sent the scalar load outside mapped storage.
The repair retains one ordinary conversion uop per CELL and its configured
ALU latency/throughput. Test FP32 -> INT32 followed by a device-addressed
embedding lookup, then three argmax/token/embedding feedback steps. Other
same-width pairs still require their own functional coverage.

The compiler diagnostic flattens elementwise casts to M32 tiles, with 32 rows
and a column count rounded to a multiple of 8. This ensures complete conversion
chains and legal packed CELL footprints. Padding is declared and consumes real
instructions/traffic; only valid output elements are compared. No FP32->BF16
intermediate rounding is substituted for the direct FP32->FP4 conversion.

Verification: real PyPTO typed casts, nonzero 4x32 signed values and exact ties;
FP32->BF16/FP8E4M3/FP4->FP32. Compare decoded values and packed backing bytes to
an independent nearest-even oracle. All runs use one core/PE, actual SSM
retirement and WSE timed storage; no Python-generated device results.
