// Emit native WSE flow milestones and byte counts for a shared test case.
#include "wse_parallel/model.hpp"

#include <algorithm>
#include <deque>
#include <iostream>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

int main(int argc, char **argv) {
  using namespace wse_parallel;
  try {
    const std::string mode=argc==2?argv[1]:"";
    const bool su_grants=mode=="--su-grants";
    const bool runtime_release=mode=="--runtime-release" || su_grants;
    const bool record_windows=mode=="--link-windows" || runtime_release;
    const bool milestones=mode=="--milestones" || mode=="--fold";
    if (argc!=1 && !record_windows && !milestones)
      throw std::runtime_error("expected --link-windows, --runtime-release, --su-grants, --milestones, or --fold");
    unsigned depth, open, count;
    if (!(std::cin >> depth >> open >> count))
      throw std::runtime_error("expected credit depth, open Calendar, flow count");
    auto cfg = hierarchical_config(8, 4, depth);
    cfg.fold_credit_periods=mode=="--fold";
    cfg.record_events=!milestones;
    cfg.record_flow_milestones=milestones;
    if (open)
      cfg.calendar.clear();
    std::vector<Flow> flows;
    for (unsigned i = 0; i < count; ++i) {
      Flow flow;
      unsigned targets;
      if (!(std::cin >> flow.id >> flow.source >> flow.nbytes >> flow.release >>
            flow.traffic_class >> targets))
        throw std::runtime_error("invalid flow");
      std::set<std::pair<unsigned, unsigned>> edges;
      for (unsigned j = 0; j < targets; ++j) {
        unsigned target;
        if (!(std::cin >> target))
          throw std::runtime_error("invalid destination");
        const auto route = tree_route(cfg, flow.source, target);
        edges.insert(route.begin(), route.end());
        flow.targets.push_back(target);
      }
      flow.edges.assign(edges.begin(), edges.end());
      flows.push_back(flow);
      for (const auto &edge : flow.edges)
        std::cout << "edge " << flow.id << ' ' << edge.first << ' '
                  << edge.second << '\n';
    }
    Result result;
    if (!runtime_release) {
      result=simulate(cfg, flows, 0);
    } else {
      // Reserve a finite source slot only when a producer offers its flow.
      // Preserve FIFO for a source that has to wait for a slot to retire.
      std::stable_sort(flows.begin(), flows.end(), [](const Flow &a, const Flow &b) {
        return std::tie(a.release,a.source) < std::tie(b.release,b.source);
      });
      System system(cfg,0);
      std::map<unsigned,std::deque<Flow>> waiting;
      auto next=flows.begin();
      const auto no_time=std::numeric_limits<std::uint64_t>::max();
      while (next!=flows.end() || !waiting.empty()) {
        auto time=next==flows.end()?no_time:next->release;
        if (!waiting.empty()) time=std::min(time,system.next_event_time());
        if (time==no_time) throw std::logic_error("source wait with no queued events");
        system.advance_until(time);
        while (next!=flows.end() && next->release==time) {
          waiting[next->source].push_back(*next);
          ++next;
        }
        for (auto it=waiting.begin(); it!=waiting.end();) {
          auto &queue=it->second;
          while (!queue.empty() && system.can_submit(it->first)) {
            queue.front().release=time;
            if (!system.submit(queue.front())) throw std::logic_error("source admission changed");
            queue.pop_front();
          }
          if (queue.empty()) it=waiting.erase(it); else ++it;
        }
      }
      system.drain();
      result=system.result();
    }
    struct Window { std::uint64_t first = 0, last = 0, wire = 0; };
    std::map<std::tuple<unsigned,unsigned,unsigned>, Window> windows;
    for (const auto &event : result.events) {
      if (event.kind == 5 || event.kind == 6) {
        std::cout << (event.kind == 5 ? "destination" : "retire") << ' '
                  << event.id << ' ' << event.node << ' ' << event.time << '\n';
        if (milestones)
          std::cout << "sequence " << event.id << ' ' << event.kind << ' '
                    << event.seq << '\n';
      }
      if (record_windows && event.kind == 3) {
        auto &window = windows[{event.id, event.node, event.direction}];
        if (!window.wire) window.first = event.time;
        window.last = event.time;
        window.wire += event.bytes;
        // The SU gateways are router 39 of each card. Retain grants on
        // their inbound local links and all outgoing ports for causal
        // reconstruction of input eligibility and link credits.
        const unsigned local = event.node % (cfg.dies_per_card * cfg.rows * cfg.cols);
        if (su_grants && (local == 31 || local == 38 || local == 39)) {
          std::cout << "su_grant " << event.id << ' ' << event.node << ' '
                    << event.direction << ' ' << event.flit << ' '
                    << event.time << ' ' << event.seq << '\n';
        }
      }
    }
    for (const auto &item : windows) {
      const auto &key = item.first;
      const auto &window = item.second;
      std::cout << "link_window " << std::get<0>(key) << ' ' << std::get<1>(key)
                << ' ' << std::get<2>(key) << ' ' << window.first << ' '
                << window.last << ' ' << window.wire << '\n';
    }
    std::cout << "summary " << result.model_time << ' ' << result.read_bytes
              << ' ' << result.write_bytes << ' ' << result.link_bytes
              << ' ' << result.credit_stalls << ' ' << result.calendar_stalls
              << ' ' << result.max_input_occupancy << '\n';
    if (milestones)
      std::cout << "work " << result.execution_steps << ' '
                << result.skipped_credit_cycles << ' ' << result.credit_folds
                << ' ' << result.build_seconds << ' ' << result.run_seconds << '\n';
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
