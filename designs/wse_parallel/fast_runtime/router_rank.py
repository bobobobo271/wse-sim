"""Owner-side N384 top-six timing from the native lowered router."""

ROUTER_OWNER_MODEL = "ssm-router-owner-top6-v1"
# Round up 243,968 B of aligned tensors in the cross-die owner witness,
# including receive buffers and all addressable rank intermediates.
OWNER_SCRATCH_BYTES = 256 << 10
# The control residual is the phase window minus measured owner SRAM service.
# Fit the two SRAM response settings using K256; table entries are per owner.
# Doorbell requests belong to the diagnostic probe ABI. Add them only when
# replaying that ABI.
OWNER_PHASES = {
    "join": (((64, 17, 0), (128, 15, 22)), 1156, 16),
    "score": (((64, 22, 0), (128, 12, 84)), 1932, 22),
    "rank": (((64, 1556, 0), (128, 946, 3130)), 48037, 494),
}


def owner_beats(phase, probe_gates=False):
    beats, _, gate_writes = OWNER_PHASES[phase]
    return ((4, 0, gate_writes), *beats) if probe_gates else beats
