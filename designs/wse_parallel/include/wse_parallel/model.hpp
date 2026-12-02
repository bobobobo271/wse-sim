#pragma once
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

namespace wse_parallel {
struct Flow {
  unsigned id = 0, source = 0;
  std::uint64_t nbytes = 0;
  std::vector<unsigned> targets;
  std::vector<std::pair<unsigned, unsigned>> edges;
  std::uint64_t release = 0;
  // 0: PGAS, 1: collective. Calendar slots are shared physical link slots.
  unsigned traffic_class = 0;
  // Dependencies refer to previously submitted flow IDs. A destination-ready
  // dependency is distinct from retirement of the entire transmission tree.
  std::vector<unsigned> wait_complete, wait_retire;
  Flow() = default;
  Flow(unsigned identity, unsigned origin, std::uint64_t bytes,
       std::vector<unsigned> destinations,
       std::vector<std::pair<unsigned, unsigned>> tree)
      : id(identity), source(origin), nbytes(bytes),
        targets(std::move(destinations)), edges(std::move(tree)) {}
};
struct Link {
  unsigned source, target, port;
  std::uint64_t hop_ticks;
  unsigned flits_per_tick;
  Link(unsigned s, unsigned t, unsigned p, std::uint64_t h, unsigned rate = 1)
      : source(s), target(t), port(p), hop_ticks(h), flits_per_tick(rate) {}
};
struct Config {
  unsigned rows = 5, cols = 8;
  unsigned cards = 1, dies_per_card = 1;
  std::uint64_t hop_ticks = 1;
  bool record_events = true;
  bool record_flow_milestones = false;
  // Offline reference mode. Skip only proven periodic credit states. Full
  // link-event recording requires this off.
  bool fold_credit_periods = false;
  unsigned source_queue_depth = 16;
  // Active + explicitly retained retired flow records, not a lifetime limit.
  unsigned max_flows = 4096;
  // Zero preserves the reviewed unbuffered mesh fixture. System scenarios
  // explicitly choose a finite number of flits per directed receive port.
  unsigned input_depth_flits = 0;
  // Host scheduling only: each GFSIM child owns this many independent routers.
  unsigned routers_per_child = 1;
  std::uint64_t max_credit_stall_ticks = 100000;
  // Ports 0..3 are local mesh; 4..7 are explicitly wired, directed links.
  std::vector<Link> links;
  // Empty = open; otherwise each slot admits the specified traffic class.
  std::vector<unsigned> calendar;
  Config() = default;
  Config(unsigned r, unsigned c, std::uint64_t hop, bool record = true)
      : rows(r), cols(c), hop_ticks(hop), record_events(record) {}
};
struct Event {
  unsigned kind = 0;
  std::uint64_t time = 0, seq = 0;
  unsigned id = 0, source = 0, node = 0;
  std::uint64_t flit = 0;
  unsigned direction = 0;
  std::uint64_t bytes = 0;
  Event() = default;
  Event(unsigned k, std::uint64_t t, std::uint64_t sequence, unsigned identity,
        unsigned origin, unsigned at, std::uint64_t fragment, unsigned port,
        std::uint64_t size)
      : kind(k), time(t), seq(sequence), id(identity), source(origin), node(at),
        flit(fragment), direction(port), bytes(size) {}
};
struct Result {
  double build_seconds = 0, run_seconds = 0;
  std::vector<Event> events;
  std::uint64_t model_time = 0, read_bytes = 0, write_bytes = 0, link_bytes = 0;
  std::uint64_t execution_steps = 0, max_batch = 0, batches = 0,
                multi_event_batches = 0;
  std::uint64_t credit_stalls = 0, calendar_stalls = 0, max_input_occupancy = 0;
  std::uint64_t skipped_credit_cycles = 0, credit_folds = 0;
};
// Explicit diagnostic wiring: 5x8 mesh/die, die gateways 38, SU at die0/39.
// Bidirectional lines avoid a cyclic channel dependency. Endpoint ports do not
// redistribute unused bandwidth. 7 flits/NoC tick = 896 GB/s per SU direction.
Config hierarchical_config(unsigned cards = 8, unsigned dies_per_card = 4,
                           unsigned input_depth_flits = 16);
// Deterministic unicast path on a connected comb tree inside each die and the
// physical line gateways. All 40 routers/die remain distinct contention nodes.
std::vector<std::pair<unsigned,unsigned>> tree_route(const Config &, unsigned source,
                                                    unsigned target);
// Persistent communication domain. submit returns false on finite source-queue
// pressure; malformed inputs throw. Calls must be serialized by the top level.
// advance_until processes all events <= time, including same-time successors,
// and returns at a Work/Xfer boundary. Time cannot move backwards. Receive
// credits cover propagation, queue residence, forwarding and local ejection.
class System {
public:
  System(const Config &, unsigned workers, bool reference_serial = false);
  ~System();
  System(const System &) = delete;
  System &operator=(const System &) = delete;
  bool submit(const Flow &);
  bool can_submit(unsigned source) const;
  // Reclaim a retired record only after consuming its trace and all dependent
  // submissions. False while active or referenced by a waiting flow. Callers
  // must keep run-global IDs unique. Link/ejection state and counters survive.
  bool release_retired(unsigned id);
  std::vector<Event> take_events();
  void advance_until(std::uint64_t time);
  // Earliest queued physical event, or UINT64_MAX when only externally
  // blocked work remains. Does not advance time or consume an event.
  std::uint64_t next_event_time() const;
  void drain();
  bool done() const;
  const Result &result() const;
private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
// Compatibility entry: all supplied flows share one System and contention state.
Result simulate(const Config &, const std::vector<Flow> &, unsigned workers,
                bool reference_serial = false);
} // namespace wse_parallel
