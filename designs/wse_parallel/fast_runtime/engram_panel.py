"""Sequential resident FP8 Engram projection panels, with direct BF16 output."""

MODEL = "ssm-engram-resident-k6144-n32-v1"
K = 6144
N = 32
SHAPE = (1, K, N)
TILE = (1, 128, N)
WEIGHT_BYTES = K * N
SCALE_BYTES = K // 32
LANE_ARENA_BYTES = 6_800_000
WEIGHT_LAYOUT = "Engram output panels resident in K128-major tile order"
WITNESS = "engram_fp8_projection_panel"

# Calibrated on one enclosing 10 ns window, with one invocation of the
# reusable panel executable; packed source operands remain resident.
READS = ((4, 576, 0), (64, 35130, 0), (128, 14147, 0))
WRITES = ((4, 0, 384), (128, 0, 90523))
RESIDUAL_CYCLES = 512346

CONTEXT_MODEL = "ssm-engram-continuous-band-k6144-n32-v1"
# One persistent native core, reusable ELF and scratch, distinct resident weight
# banks and retained BF16 outputs. The first reuse still changes cache state;
# subsequent panels use the steady reuse profile. Never carry this state across
# separate bands or grant a code-cache hit to a different executable.
CONTEXT_PROFILES = {
    "engram-band-first": (
        ((4, 576, 0), (64, 35430, 0), (128, 14130, 0)),
        ((4, 0, 384), (128, 0, 90519)),
        509914,
    ),
    "engram-band-second": (
        ((4, 576, 0), (64, 21442, 0), (128, 14151, 0)),
        ((4, 0, 384), (128, 0, 90682)),
        580762,
    ),
    "engram-band-reuse": (
        ((4, 576, 0), (64, 21415, 0), (128, 14139, 0)),
        ((4, 0, 384), (128, 0, 90680)),
        535017,
    ),
}


def context(index):
    if index < 0:
        raise ValueError("negative panel index")
    return (
        "engram-band-first"
        if index == 0
        else "engram-band-second" if index == 1 else "engram-band-reuse"
    )


def profile(opcode=None):
    return (
        (READS, WRITES, RESIDUAL_CYCLES) if opcode is None else CONTEXT_PROFILES[opcode]
    )
