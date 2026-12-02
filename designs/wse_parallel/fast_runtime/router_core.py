"""Native local SRAM and residual cycles for the production text router."""

from itertools import pairwise

SSM_LOCAL = "ssm-local"
ROUTER_CORE_MODEL = "ssm-router-local-5120x48-n384-v2"

# Per physical lane, calibrated at 10 ns SRAM first response. Entries
# contain (beat bytes, reads, writes) and rounded cycles outside SRAM
# service. The gated reference's four-byte doorbells are excluded.
LOCAL_ROUTER_CALIBRATION = {
    "activation": (((64, 286, 0), (128, 80, 160)), 1038),
    "weight": (((64, 132, 0), (128, 3840, 15328)), 81329),
    "projection": (((64, 92, 0), (128, 7848, 362)), 28983),
    "join": (((64, 269, 0), (128, 16, 20)), 0),
    "score": (((64, 36, 0), (128, 12, 84)), 1072),
    "rank": (((64, 1380, 0), (128, 931, 3126)), 24498),
}

# The owner's prefetched instruction lines overlap the join/score boundary.
# External first response moves the service of those lines between phases.
# Interpolate the 64 B fetch counts measured with seed 1017. Leave all data
# beats and the remaining core cycles unchanged. Outside the observed range
# hold the nearest count; first response still changes each beat's cost.
OWNER_FETCH_CURVE = (
    (330, 280, 22),
    (660, 269, 36),
    (1320, 246, 60),
    (2640, 255, 53),
)


def owner_local_beats(phase, first_ticks):
    beats, _ = LOCAL_ROUTER_CALIBRATION[phase]
    if phase not in ("join", "score"):
        return beats
    column = 1 if phase == "join" else 2
    fetches = OWNER_FETCH_CURVE[-1][column]
    for left, right in pairwise(OWNER_FETCH_CURVE):
        if first_ticks <= right[0]:
            offset = max(0, first_ticks - left[0])
            span = right[0] - left[0]
            fetches = (
                left[column] * (span - offset) + right[column] * offset + span // 2
            ) // span
            break
    return ((64, fetches, 0), *beats[1:])


def retime_owner_access(op, first_ticks):
    """Update one declared router access for an offline response holdout."""
    if phase := op.get("router_owner_phase"):
        beats = owner_local_beats(phase, first_ticks)
        return {**op, "sram_beats": beats, "bytes": op["cores"] * beat_bytes(beats)}
    return op


def local_cast_beats(phase):
    beats, _ = LOCAL_ROUTER_CALIBRATION[phase]
    return (
        tuple((n, r, 0) for n, r, _ in beats if r),
        tuple((n, 0, w) for n, _, w in beats if w),
    )


def local_panel_beats():
    # The eight other reads and 360 writes are for partial sums and
    # previously dirty lines. The final two stores publish the result.
    return ((64, 92, 0), (128, 7840, 0)), ((128, 8, 360),), ((128, 0, 2),)


def beat_bytes(beats):
    return sum(n * (r + w) for n, r, w in beats)
