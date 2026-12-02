"""Effective WSE parameters and open items for a sealed performance scenario."""

TOPOLOGY_DEFAULTS = {
    "noc_hop_cycles": 1,
    "interdie_hop_cycles": 8,
    "su_propagation_ticks": 6600,
    "hbm_first_response_ticks": 13200,
    "credits_per_directed_link": 16,
    "endpoint_transactions": 16,
    "calendar_slots": 16,
    "collective_slots": 12,
    "batcher_wire_Bps_per_port": 128_000_000_000,
    "batcher_port_model": "collective_proxy",
}
SRAM_FIRST_TICKS = 660

# These are provisional timing inputs, not measurements. The scale of each
# value is chosen for the service boundary it represents in this scenario.
ESTIMATES = {
    "noc_hop_cycles": (
        "NoC cycle",
        "One 2 GHz clock for local router/link traversal.",
        "Per-hop path propagation and slot phase.",
    ),
    "interdie_hop_cycles": (
        "NoC cycle",
        "4 ns for a short on-package transfer and retiming; allowance above one local hop.",
        "Adjacent die gateways in both directions.",
    ),
    "su_propagation_ticks": (
        "1/66 ns tick",
        "100 ns budget for adjacent-device serial link, framing and receive pipeline.",
        "Adjacent-card propagation and credit reuse.",
    ),
    "hbm_first_response_ticks": (
        "1/66 ns tick",
        "200 ns controller channel and first-response budget; bytes are charged separately.",
        "HBM service setup before the shared card transfer.",
    ),
    "credits_per_directed_link": (
        "credit",
        "Choose a finite 16-credit window as in the native verification scenario.",
        "Native receive flits; fast path uses active-flow admission and SU credit turnover.",
    ),
    "endpoint_transactions": (
        "operation",
        "Finite window of 16 concurrent services for the modeled memory endpoint.",
        "HBM card service admission and local SRAM range admission.",
    ),
    "batcher_wire_Bps_per_port": (
        "B/s per port",
        "One 64-byte NoC-rate port at 2 GHz pending Batcher interface sizing.",
        "Batcher boundary resources when used; no charge to kernel-to-kernel traffic in external_only mode.",
    ),
}


def ledger(hardware, architecture_revision):
    topology = hardware["topology"]
    for key, expected in {
        "cards": 8,
        "dies_per_card": 4,
        "cores_per_die": 34,
        "batchers_per_die": 2,
        "core_hz": 1_650_000_000,
        "noc_hz": 2_000_000_000,
    }.items():
        if hardware[key]["value"] != expected:
            raise ValueError(
                f"unsupported WSE scenario: {key}={hardware[key]['value']}"
            )
    if (
        hardware["core_period_ticks"] != 40
        or hardware["noc_period_ticks"] != 33
        or hardware["flit"]["payload_bytes"] != 52
        or hardware["flit"]["wire_bytes"] != 64
        or topology.get("credit_return_delay_noc_cycles", 0) != 0
    ):
        raise ValueError("unsupported clocks, packet format or credit return delay")
    fixed = {
        "routers_per_die": 40,
        "mesh": [5, 8],
        "core_routers": [0, 33],
        "batcher_routers": [34, 35],
        "hbm_routers": [36, 37],
        "interdie_router": 38,
        "su_router": 39,
    }
    for key, expected in fixed.items():
        if topology.get(key) != expected:
            raise ValueError(
                f"unsupported route geometry: topology.{key}={topology.get(key)}"
            )
    spec = f"PTO-ISA/wse-model@{architecture_revision}"
    entries = {}

    def add(key, value, unit, source, basis, used_by):
        entries[key] = {
            "value": value,
            "unit": unit,
            "source": source,
            "basis": basis,
            "used_by": used_by,
        }

    known = {
        "cards": ("card", "User target scenario", "Request and expert ownership"),
        "dies_per_card": ("die/card", f"{spec} §1.2", "Card hierarchy"),
        "cores_per_die": (
            "core/die",
            f"{spec} §1.2",
            "Card hierarchy and per-core placement",
        ),
        "batchers_per_die": (
            "Batcher/die",
            f"{spec} §2.1",
            "External boundary endpoint mapping",
        ),
        "core_hz": ("Hz", f"{spec} §2.2", "Core event timebase"),
        "noc_hz": ("Hz", f"{spec} §2.2", "NoC event timebase"),
        "hbm_bytes_per_card": (
            "B/card",
            "User target scenario",
            "Card capacity admission",
        ),
        "hbm_Bps_per_card": (
            "B/s/card",
            "User target scenario; all 8 assumed controller ports share",
            "Card HBM service budget",
        ),
        "sram_bytes_per_core": (
            "B/core",
            f"{spec} §3.3; user baseline",
            "Per-core capacity admission; unassigned SRAM excluded",
        ),
        "sram_Bps_per_core": (
            "B/s/core",
            f"{spec} §4.4; entire core budget",
            "SRAM port service",
        ),
        "noc_wire_Bps_per_direction": (
            "B/s/direction",
            f"{spec} §4.4; 64 B per 2 GHz cycle",
            "NoC link service",
        ),
        "su_tx_wire_Bps_per_card": (
            "B/s/card, one direction",
            f"{spec} §4.4; 64 × 224 Gbit/s",
            "Scale-Up physical card TX budget",
        ),
    }
    for key, (unit, basis, uses) in known.items():
        entry = hardware[key]
        add(key, entry["value"], unit, entry["source"], basis, uses)

    for key, (unit, basis, uses) in ESTIMATES.items():
        add(
            f"topology.{key}",
            topology.get(key, TOPOLOGY_DEFAULTS[key]),
            unit,
            "assumed",
            basis,
            uses,
        )

    add(
        "sram_first_ticks",
        hardware.get("sram_first_ticks", SRAM_FIRST_TICKS),
        "1/66 ns tick",
        "assumed",
        "10 ns local port and first-response allowance consistent with the current offline SSM interface test setup.",
        "SRAM service setup, including batched serial requests.",
    )
    policy = topology.get("batcher_port_model", TOPOLOGY_DEFAULTS["batcher_port_model"])
    add(
        "topology.batcher_port_model",
        policy,
        "mode",
        "documented" if policy == "external_only" else "assumed",
        f"{spec} §2.1 confines Batcher to external distribution and collection.",
        "Charge explicit Batcher injection/ejection endpoints.",
    )
    add(
        "topology.layout",
        {k: topology[k] for k in fixed},
        "router index or count",
        "assumed",
        f"{spec} Q1 leaves 40/48 open; choose the tested 5×8 native scenario.",
        "Route and occupancy mapping. 48-router case is not implemented.",
    )
    add(
        "topology.wiring",
        [topology["die_wiring"], topology["card_wiring"]],
        "route topology",
        "assumed",
        "Bidirectional lines are the finite native WSE reference topology; no unspecified all-to-all fabric.",
        "Cross-die and cross-card directed links.",
    )
    add(
        "topology.su_port_split",
        2,
        "ports/card",
        "assumed",
        "Two equal TX budgets fit the line gateways; inactive edge port bandwidth is not borrowed.",
        "896 GB/s at baseline per adjacent-card directed link.",
    )
    slots = topology.get("calendar_slots", TOPOLOGY_DEFAULTS["calendar_slots"])
    collective = topology.get("collective_slots", TOPOLOGY_DEFAULTS["collective_slots"])
    add(
        "topology.calendar",
        {
            "period": slots,
            "collective_slots": collective,
            "pgas_slots": slots - collective,
            "open": topology.get("open_calendar", False),
        },
        "NoC cycles",
        "assumed",
        f"{spec} §4.1 gives priority semantics; 12+4 is the native test allocation, not hardware arbitration measurement.",
        "Periodic collection/PGAS service grants; PGAS takes remaining slots.",
    )
    add(
        "topology.credit_return_delay_noc_cycles",
        0,
        "NoC cycle",
        "assumed",
        "Native credit released on consumption; no separate return-link flight is modeled.",
        "Native credit baseline and the fast credit-turnover approximation.",
    )
    add(
        "topology.sram_ports_per_core",
        1,
        "shared read/write port/core",
        "assumed",
        f"{spec} Q8 leaves banks and ports open; use a serialized port with a shared whole-core budget.",
        "SRAM read/write contention.",
    )
    add(
        "topology.hbm_controller_count",
        8,
        "controllers/card",
        "assumed",
        "Two controllers per die in the current port layout; equal logical static striping.",
        "Placement and traffic; bandwidth remains one shared card budget.",
    )
    add(
        "flit",
        hardware["flit"],
        "B/flit",
        "documented",
        "Pinned WSE_parallel native protocol; distinct payload and wire accounting.",
        "Forwarded bytes and link charge.",
    )

    return {
        "schema_version": "wse-effective-parameters-1",
        "units": "decimal B/GB/TB; integer tick = 1/66 ns",
        "whitepaper_revision": architecture_revision,
        "parameters": entries,
        "pending": [
            {
                "areas": [
                    "topology.layout",
                    "topology.wiring",
                    "topology.interdie_hop_cycles",
                    "topology.su_propagation_ticks",
                    "topology.su_port_split",
                ],
                "needs": "Actual die mesh/reticle bridging, Scale-Up wiring, latencies and clock-domain crossings (Q1/Q2).",
            },
            {
                "areas": [
                    "sram_first_ticks",
                    "topology.sram_ports_per_core",
                    "topology.hbm_first_response_ticks",
                    "topology.hbm_controller_count",
                ],
                "needs": "Memory banks, port granularity, request/response latency, HBM controller layout and arbitration (Q8/Q16).",
            },
            {
                "areas": [
                    "topology.credits_per_directed_link",
                    "topology.endpoint_transactions",
                    "topology.calendar",
                    "topology.credit_return_delay_noc_cycles",
                ],
                "needs": "Link/endpoint buffers, credit return latency and slot allocation, especially when branches contend (Q13/Q14).",
            },
            {
                "areas": ["topology.batcher_wire_Bps_per_port"],
                "needs": "Batcher partition, external IO bandwidth, and image/cache-fill timing (Q3/Q4). Initialization and host IO are outside the steady-state prediction.",
            },
            {
                "areas": ["sram_bytes_per_core"],
                "needs": "Physical allocation and usable capacity of the other 8.4 GB of nominal SRAM, which is excluded here (Q16).",
            },
        ],
    }
