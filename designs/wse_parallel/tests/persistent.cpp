#include "wse_parallel/model.hpp"
#include <iostream>
#include <set>
#include <stdexcept>
#include <tuple>

using namespace wse_parallel;
void require(bool b, const char *message) {
  if (!b) throw std::runtime_error(message);
}
std::uint64_t at(const Result &r, unsigned id, unsigned kind) {
  for (const auto &e : r.events)
    if (e.id == id && e.kind == kind) return e.time;
  throw std::runtime_error("missing event");
}
Result scenario(unsigned workers, bool reference) {
  Config c{1, 3, 1};
  c.source_queue_depth = 2;
  System system(c, workers, reference);
  require(system.next_event_time()==UINT64_MAX,"new system has no autonomous event");
  Flow a{71, 0, 52, {0}, {{0, 1}, {1, 2}}};
  a.release = 5;
  require(system.submit(a), "first submission");
  require(system.next_event_time()==5,"release deadline is externally visible");
  Flow b{19, 0, 104, {2}, {{0, 1}, {1, 2}}};
  b.release = 5;
  require(system.submit(b), "same source queued");
  Flow pressure{20, 0, 52, {1}, {{0, 1}}};
  pressure.release = 5;
  require(!system.submit(pressure), "finite source queue backpressure");
  system.advance_until(4);
  require(system.result().events.empty(), "nonzero release respected");
  Flow cflow{31, 1, 52, {2}, {{1, 2}}};
  cflow.release = 5;
  cflow.wait_complete = {71};
  require(system.submit(cflow), "runtime dependent injection");
  Flow d{41, 2, 52, {1}, {{2, 1}}};
  d.release = 5;
  d.wait_retire = {71};
  require(system.submit(d), "retirement dependency");
  system.advance_until(6);
  require(at(system.result(), 71, 5) == 5, "local destination visibility");
  require(at(system.result(), 31, 1) == 5, "completion releases dependent");
  system.advance_until(20);
  require(system.done(), "all flows complete and drained");
  require(system.next_event_time()==UINT64_MAX,"drained system has no deadline");
  require(at(system.result(), 41, 1) >= 8, "tree retirement waits for tail");
  require(at(system.result(), 19, 1) >= 8, "same source serialized through retirement");
  system.drain();
  pressure.release = 21;
  require(system.submit(pressure), "instance reused after idle");
  system.advance_until(30);
  require(system.done(), "reused domain drained");
  const auto &r = system.result();
  require(r.read_bytes == 312 && r.write_bytes == 312, "payload conservation");
  require(r.link_bytes == 576, "52B payload / 64B wire conservation");
  return r;
}
void recycle(unsigned workers) {
  Config c{1,3,1}; c.max_flows=2;
  System system(c,workers);
  for (unsigned i=0;i<80;++i) {
    Flow f{100+i,0,104,{2},{{0,1},{1,2}}};
    f.release=i*16;
    require(system.submit(f),"recycled submission");
    require(!system.release_retired(f.id),"active flow cannot be reclaimed");
    system.advance_until(i*16+15);
    require(system.done(),"recycled flow drained");
    const auto events=system.take_events();
    require(!events.empty() && system.result().events.empty(),"streamed event ownership");
    require(system.release_retired(f.id),"retired record reclaimed");
  }
  require(system.result().read_bytes==80*104 && system.result().write_bytes==80*104,
          "recycling preserves aggregate payload");
  require(system.result().link_bytes==80*4*64,"recycling preserves link service");
}
Result fold_during_runtime(bool fold, bool multicast) {
  auto cfg=hierarchical_config(1,4,16);
  cfg.record_events=false;
  cfg.record_flow_milestones=true;
  cfg.fold_credit_periods=fold;
  System net(cfg,0);
  const std::vector<unsigned> targets=multicast ? std::vector<unsigned>{36,0,8,40}
                                                 : std::vector<unsigned>{0};
  std::set<std::pair<unsigned,unsigned>> tree;
  for (unsigned target:targets) {
    const auto path=tree_route(cfg,36,target);
    tree.insert(path.begin(),path.end());
  }
  Flow load{101,36,65536,targets,{tree.begin(),tree.end()}};
  load.release=10;
  require(net.submit(load),"submit bulk stream");
  net.advance_until(1800);
  require(net.next_event_time()>1800,"bounded advancement consumed a future event");
  if (fold) require(net.result().skipped_credit_cycles>0,"stable interval was not folded");
  Flow late{115,148,320,{0},tree_route(cfg,148,0)};
  late.release=2300;
  require(net.submit(late),"submit new runtime contender");
  Flow after{200,36,384,{0},tree_route(cfg,36,0)};
  after.release=2300; after.wait_retire={115};
  require(net.submit(after),"submit gated same-source successor");
  net.advance_until(2400);
  require(net.next_event_time()>2400,"fold crossed caller horizon");
  net.drain();
  require(net.done(),"folded network did not drain");
  const auto &r=net.result();
  require(r.read_bytes==65536+320+384 && r.write_bytes==targets.size()*65536+320+384,
          "folded runtime payload conservation");
  return net.result();
}
void compare_credit_folds(bool multicast) {
  const auto a=fold_during_runtime(false,multicast), b=fold_during_runtime(true,multicast);
  require(a.events.size()==b.events.size(),"fold changed milestone count");
  for (size_t i=0;i<a.events.size();++i) {
    const auto &u=a.events[i], &v=b.events[i];
    require(std::tie(u.kind,u.time,u.seq,u.id,u.source,u.node,u.flit,u.direction,u.bytes)==
            std::tie(v.kind,v.time,v.seq,v.id,v.source,v.node,v.flit,v.direction,v.bytes),
            "fold changed milestone or sequence");
  }
  require(std::tie(a.model_time,a.link_bytes,a.read_bytes,a.write_bytes,a.credit_stalls,
                   a.calendar_stalls,a.max_input_occupancy,a.batches,a.multi_event_batches)==
          std::tie(b.model_time,b.link_bytes,b.read_bytes,b.write_bytes,b.credit_stalls,
                   b.calendar_stalls,b.max_input_occupancy,b.batches,b.multi_event_batches),
          "fold changed native physical counters");
  require(b.execution_steps<a.execution_steps,"fold did not reduce host work");
}
int main() {
  try {
    compare_credit_folds(false);
    compare_credit_folds(true);
    const auto reference = scenario(0, true);
    for (unsigned workers : {0u, 1u, 2u, 4u}) {
      recycle(workers);
      const auto result = scenario(workers, false);
      require(result.model_time == reference.model_time, "model time differs");
      require(result.events.size() == reference.events.size(), "event count differs");
      for (size_t i = 0; i < result.events.size(); ++i) {
        const auto &a = result.events[i], &b = reference.events[i];
        require(std::tie(a.kind,a.time,a.seq,a.id,a.source,a.node,a.flit,a.direction,a.bytes) ==
                std::tie(b.kind,b.time,b.seq,b.id,b.source,b.node,b.flit,b.direction,b.bytes),
                "canonical event mismatch");
      }
    }
    std::cout << "PASS persistent same-source/release/dependency/backpressure/reuse; "
              << "reference=batch=workers1/2/4; events=" << reference.events.size() << '\n';
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
