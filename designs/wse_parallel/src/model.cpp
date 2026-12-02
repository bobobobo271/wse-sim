#include "wse_parallel/model.hpp"
#include "SimModule.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <deque>
#include <limits>
#include <map>
#include <queue>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>

namespace wse_parallel {
namespace {
using Tick = std::uint64_t;
Tick later(Tick t, Tick delta) {
  if (delta > std::numeric_limits<Tick>::max() - t)
    throw std::overflow_error("model time overflow");
  return t + delta;
}
constexpr unsigned Ports = 8;
unsigned nodes(const Config &c) {
  const Tick n = Tick(c.rows) * c.cols * c.cards * c.dies_per_card;
  if (!c.rows || !c.cols || Tick(c.rows)*c.cols > 48 || !c.cards ||
      !c.dies_per_card || n > 1536 || !c.hop_ticks)
    throw std::invalid_argument("require 1..48 routers/die, <=1536 total, positive latency");
  return unsigned(n);
}
Link link_at(unsigned a, unsigned port, const Config &c) {
  const unsigned size=c.rows*c.cols, local=a%size;
  if (port==0 && local>=c.cols) return Link(a,a-c.cols,port,c.hop_ticks);
  if (port==1 && local%c.cols) return Link(a,a-1,port,c.hop_ticks);
  if (port==2 && local%c.cols+1<c.cols) return Link(a,a+1,port,c.hop_ticks);
  if (port==3 && local+c.cols<size) return Link(a,a+c.cols,port,c.hop_ticks);
  for (const auto &link:c.links) if (link.source==a && link.port==port) return link;
  throw std::invalid_argument("unwired physical port");
}
unsigned direction(unsigned a, unsigned b, const Config &c) {
  for (unsigned d=0;d<Ports;++d) {
    try { if (link_at(a,d,c).target==b) return d; }
    catch (const std::invalid_argument &) {}
  }
  throw std::invalid_argument("tree edge must connect physical neighbors");
}
struct Plan {
  Flow flow;
  Tick generation = 0;
  std::vector<std::array<int, Ports>> peers;
  std::vector<bool> targets;
};
std::vector<Plan> validate(const Config &c, const std::vector<Flow> &flows) {
  const unsigned n = nodes(c);
  if (c.fold_credit_periods && (c.record_events || !c.input_depth_flits))
    throw std::invalid_argument("period folding requires credits and milestone-only tracing");
  std::set<std::pair<unsigned,unsigned>> wired;
  for (const auto &l:c.links)
    if (l.source>=n || l.target>=n || l.source==l.target || l.port<4 ||
        l.port>=Ports || !l.hop_ticks || !l.flits_per_tick || l.flits_per_tick>7 ||
        !wired.insert({l.source,l.port}).second)
      throw std::invalid_argument("invalid or duplicate directed link");
  for (auto slot:c.calendar) if (slot>1) throw std::invalid_argument("unknown traffic class");
  std::set<unsigned> ids;
  std::vector<Plan> plans;
  for (const auto &f : flows) {
    if (f.source >= n || !f.nbytes || f.targets.empty() || f.traffic_class>1 ||
        !ids.insert(f.id).second)
      throw std::invalid_argument(
          "flow requires unique id, bytes and targets");
    if (!c.calendar.empty() && std::find(c.calendar.begin(),c.calendar.end(),f.traffic_class)==c.calendar.end())
      throw std::invalid_argument("traffic class has no Calendar slot");
    Plan p;
    p.flow=f;
    p.peers.resize(n);
    p.targets.resize(n);
    for (auto &ports : p.peers)
      ports.fill(-1);
    for (auto t : f.targets) {
      if (t >= n || p.targets[t])
        throw std::invalid_argument("invalid target");
      p.targets[t] = true;
    }
    std::vector<unsigned> indegree(n);
    for (const auto &edge : f.edges) {
      unsigned a = edge.first, b = edge.second;
      if (a >= n || b >= n)
        throw std::invalid_argument("edge outside mesh");
      unsigned d = direction(a, b, c);
      if (p.peers[a][d] >= 0 || ++indegree[b] > 1 || b == f.source)
        throw std::invalid_argument("edges must form a directed tree");
      p.peers[a][d] = int(b);
    }
    std::vector<bool> reached(n);
    std::vector<unsigned> todo{f.source};
    while (!todo.empty()) {
      unsigned a = todo.back();
      todo.pop_back();
      if (reached[a])
        throw std::invalid_argument("cyclic tree");
      reached[a] = true;
      for (int b : p.peers[a])
        if (b >= 0)
          todo.push_back(unsigned(b));
    }
    for (unsigned a = 0; a < n; ++a) {
      if ((p.targets[a] || indegree[a]) && !reached[a])
        throw std::invalid_argument("disconnected tree or unreachable target");
      for (int b : p.peers[a])
        if (b >= 0 && !reached[a])
          throw std::invalid_argument("disconnected tree");
    }
    plans.push_back(std::move(p));
  }
  std::sort(plans.begin(), plans.end(), [](const Plan &a, const Plan &b) {
    return a.flow.source < b.flow.source;
  });
  return plans;
}
struct SourceState {
  Tick outstanding = 0;
  unsigned roots = 0;
  std::vector<bool> remaining;
  bool done = false;
};
struct NodeState {
  Tick ejection = 0, write = 0;
  std::array<Tick, Ports> link{};
  std::array<unsigned, Ports> link_used{};
  std::vector<Tick> received;
  std::vector<Tick> generation;
};
struct Request {
  Event event;
  unsigned plan = 0;
  SourceState source;
  bool credit = true;
};
struct Reply {
  Event event;
  unsigned plan = 0;
  SourceState source;
  std::vector<Event> generated;
  Tick read = 0, write = 0, link = 0;
};
class Node final : public gfsim::SimModule {
  gfsim::SimQueue<Request> *input_;
  gfsim::SimQueue<Reply> *output_;
  const Config &config_;
  const std::vector<Plan> &plans_;
  std::vector<NodeState> states_;
  NodeState next_;
  unsigned active_node_ = 0;
  bool active_ = false;

public:
  Node(unsigned index, gfsim::SimQueue<Request> *in,
       gfsim::SimQueue<Reply> *out, const Config &c,
       const std::vector<Plan> &plans)
      : SimModule("node_" + std::to_string(index)), input_(BindInput(in)),
        output_(BindOutput(out)), config_(c), plans_(plans) {
    states_.resize(c.routers_per_child);
    for (auto &state:states_) state.received.resize(plans.size());
  }
  NodeState &state(unsigned router) { return states_.at(router%config_.routers_per_child); }
  void Build() override { SetObjectCapacity(0); }
  void Work() override {
    active_ = false;
    if (input_->Empty() || output_->Full())
      return;
    const auto request = input_->Front();
    auto r = std::make_shared<Reply>();
    r->event = request->event;
    r->plan = request->plan;
    r->source = request->source;
    active_node_=r->event.node%config_.routers_per_child;
    next_ = states_[active_node_];
    next_.received.resize(plans_.size());
    next_.generation.resize(plans_.size());
    active_ = true;
    auto &e = r->event;
    auto &s = r->source;
    const auto &p = plans_[r->plan];
    if (next_.generation[r->plan] != p.generation) {
      next_.received[r->plan] = 0;
      next_.generation[r->plan] = p.generation;
    }
    const Tick flits = (p.flow.nbytes - 1) / 52 + 1;
    auto schedule = [&](unsigned kind, Tick time, unsigned node, Tick flit = 0,
                        unsigned d = 0) {
      r->generated.push_back(
          Event{kind, time, 0, e.id, e.source, node, flit, d, 0});
      if (kind == 2 || kind == 3 || kind == 4 || kind == 9)
        ++s.outstanding;
    };
    if (e.kind == 2 || e.kind == 3 || e.kind == 4 || e.kind == 9) {
      if (!s.outstanding)
        throw std::logic_error("outstanding underflow");
      --s.outstanding;
    }
    if (e.kind == 1) {
      e.bytes = r->read = p.flow.nbytes;
      bool edges = false;
      for (int peer : p.peers[e.node])
        edges |= peer >= 0;
      if (edges)
        schedule(2, e.time, e.node);
      if (p.targets[e.node]) {
        next_.write = std::max(next_.write, e.time);
        schedule(5, next_.write, e.node);
      }
    } else if (e.kind == 2 || e.kind == 4) {
      unsigned mask = 0;
      for (unsigned d = 0; d < Ports; ++d)
        if (p.peers[e.node][d] >= 0) {
          mask |= 1u << d;
          schedule(3, e.time, e.node, e.flit, d);
        }
      if (e.kind == 2)
        s.roots = mask;
      else if (p.targets[e.node])
        schedule(9, e.time, e.node, e.flit);
    } else if (e.kind == 3) {
      Tick ready = std::max(e.time, next_.link[e.direction]);
      const auto wire=link_at(e.node,e.direction,config_);
      if (next_.link[e.direction]==e.time && next_.link_used[e.direction]>=wire.flits_per_tick)
        ready=later(e.time,1);
      Tick calendar=e.time;
      while (!config_.calendar.empty() &&
             config_.calendar[calendar%config_.calendar.size()]!=p.flow.traffic_class)
        calendar=later(calendar,1);
      if (ready != e.time || calendar!=e.time || !request->credit) {
        const Tick retry=std::max(ready,calendar);
        schedule(3, retry>e.time?retry:later(e.time,1), e.node, e.flit, e.direction);
        e.kind = ready!=e.time?11:calendar!=e.time?15:13;
      } else {
        if (next_.link[e.direction]!=e.time) next_.link_used[e.direction]=0;
        next_.link[e.direction] = e.time;
        ++next_.link_used[e.direction];
        e.bytes = r->link = 64;
        if (e.node == e.source) {
          s.roots &= ~(1u << e.direction);
          if (!s.roots && e.flit + 1 < flits)
            schedule(2, later(e.time, 1), e.node, e.flit + 1);
        }
        schedule(4, later(e.time, wire.hop_ticks),
                 unsigned(p.peers[e.node][e.direction]), e.flit);
      }
    } else if (e.kind == 9) {
      if (next_.ejection > e.time) {
        schedule(9, next_.ejection, e.node, e.flit);
        e.kind = 12;
      } else {
        next_.ejection = later(e.time, 1);
        e.bytes = e.flit + 1 < flits ? 52 : p.flow.nbytes - e.flit * 52;
        if (++next_.received[r->plan] == flits) {
          next_.write = std::max(next_.write, e.time);
          schedule(5, next_.write, e.node);
        }
      }
    } else if (e.kind == 5) {
      e.bytes = r->write = p.flow.nbytes;
      s.remaining[e.node] = false;
      if (std::none_of(s.remaining.begin(), s.remaining.end(),
                       [](bool b) { return b; }))
        schedule(6, e.time, e.source);
    } else if (e.kind == 6) {
      if (s.outstanding)
        schedule(6, later(e.time, 1), e.source);
      else
        s.done = true;
    } else
      throw std::logic_error("unsupported event");
    output_->Write(std::move(r));
    input_->Pop();
    GetSim()->MarkProgress();
  }
  void Xfer() override {
    if (active_)
      states_[active_node_] = next_;
  }
  void Reset() override {
    states_.assign(config_.routers_per_child,NodeState{});
    for (auto &state:states_) state.received.resize(plans_.size());
    next_=NodeState{}; active_node_=0;
    active_ = false;
  }
  void ReportStat() override {}
};
struct Later {
  bool operator()(const Event &a, const Event &b) const {
    return a.time != b.time ? a.time > b.time : a.seq > b.seq;
  }
};
class Root final : public gfsim::SimModule {
  const Config config_;
  std::vector<Plan> plans_;
  const bool reference_;
  std::vector<SourceState> sources_;
  std::vector<gfsim::SimQueue<Request> *> requests_;
  std::vector<gfsim::SimQueue<Reply> *> replies_;
  std::priority_queue<Event, std::vector<Event>, Later> heap_;
  std::vector<Event> batch_;
  std::map<unsigned, unsigned> by_id_;
  std::vector<bool> started_, completed_;
  std::vector<unsigned> occupancy_;
  Tick sequence_ = 0;
  Tick generation_ = 0, last_credit_progress_ = 0;
  using CreditKey = std::pair<unsigned,unsigned>;
  using FlitKey = std::tuple<unsigned,unsigned,Tick>;
  struct Held { CreditKey input; unsigned remaining; };
  std::map<CreditKey,unsigned> credits_;
  std::map<FlitKey,Held> held_;
  std::vector<Node *> routers_;
  std::set<unsigned> used_routers_;
  struct Snapshot {
    Tick time, sequence, link_bytes, credit_stalls, calendar_stalls, batches,
         multi_event_batches;
    std::vector<Tick> key, source_flit;
  };
  std::deque<Snapshot> periods_;
  Tick next_probe_ = 0;
  void consume(const Event &e) {
    if (e.node==e.source) return;
    auto it=held_.find(FlitKey(e.id,e.node,e.flit));
    if (it==held_.end() || !it->second.remaining) throw std::logic_error("missing receive credit");
    if (!--it->second.remaining) {
      auto &occupied=credits_[it->second.input];
      if (!occupied) throw std::logic_error("credit underflow");
      --occupied; held_.erase(it);
    }
  }
  void credit_commit(const Reply &r) {
    const auto &e=r.event;
    if (e.kind==15) ++result.calendar_stalls;
    if (!config_.input_depth_flits) return;
    if (e.kind==13) {
      ++result.credit_stalls;
      if (e.time-last_credit_progress_>config_.max_credit_stall_ticks)
        throw std::runtime_error("receive-credit deadlock: flow="+std::to_string(e.id)+
          " node="+std::to_string(e.node)+" tick="+std::to_string(e.time));
    }
    if (e.kind==3) {
      const auto link=link_at(e.node,e.direction,config_);
      const CreditKey key(e.node,e.direction);
      auto &occupied=credits_[key];
      if (++occupied>config_.input_depth_flits) throw std::logic_error("receive credit overflow");
      result.max_input_occupancy=std::max<Tick>(result.max_input_occupancy,occupied);
      const auto &p=plans_[r.plan];
      unsigned remaining=p.targets[link.target]?1:0;
      for (auto peer:p.peers[link.target]) remaining+=peer>=0;
      if (!held_.insert({FlitKey(e.id,link.target,e.flit),Held{key,remaining}}).second)
        throw std::logic_error("duplicate flit reservation");
      consume(e);
      last_credit_progress_=e.time;
    } else if (e.kind==9) {
      consume(e); last_credit_progress_=e.time;
    } else if (e.kind==4) {
      const auto it=held_.find(FlitKey(e.id,e.node,e.flit));
      if (it==held_.end()) throw std::logic_error("arrival without reservation");
      if (!it->second.remaining) { --credits_[it->second.input]; held_.erase(it); }
    }
  }
  std::vector<unsigned> free_slots_;

public:
  Result result;
  bool can_submit(unsigned source) const {
    return source<occupancy_.size() && occupancy_[source]<config_.source_queue_depth &&
      (!free_slots_.empty() || plans_.size()<config_.max_flows);
  }
  Root(gfsim::SimSystem *sim, Config c, std::vector<Plan> p, bool reference)
      : SimModule("wse_parallel", sim), config_(c), plans_(std::move(p)),
        reference_(reference), sources_(plans_.size()),
        occupancy_(nodes(c)) {}
  bool submit(const Flow &flow, Tick now) {
    auto checked = validate(config_, {flow});
    if (flow.release < now)
      throw std::invalid_argument("release precedes current system time");
    if (by_id_.count(flow.id))
      throw std::invalid_argument("duplicate flow id");
    for (const auto *deps : {&flow.wait_complete, &flow.wait_retire})
      for (unsigned id : *deps)
        if (!by_id_.count(id))
          throw std::invalid_argument("dependency must name a prior flow");
    if (occupancy_[flow.source] >= config_.source_queue_depth)
      return false;
    if (free_slots_.empty() && plans_.size() >= config_.max_flows)
      throw std::length_error("flow history capacity exhausted");
    unsigned slot;
    if (free_slots_.empty()) {
      slot = unsigned(plans_.size());
      plans_.emplace_back(); sources_.emplace_back();
      started_.push_back(false); completed_.push_back(false);
    } else {
      slot=free_slots_.back(); free_slots_.pop_back();
    }
    by_id_[flow.id] = slot;
    plans_[slot] = std::move(checked.front());
    plans_[slot].generation = ++generation_;
    SourceState state;
    state.remaining = plans_[slot].targets;
    sources_[slot] = std::move(state);
    started_[slot] = false;
    completed_[slot] = false;
    if (config_.fold_credit_periods) {
      periods_.clear();
      for (const auto &edge : flow.edges) {
        used_routers_.insert(edge.first);
        used_routers_.insert(edge.second);
      }
      used_routers_.insert(flow.source);
    }
    ++occupancy_[flow.source];
    admit(now);
    return true;
  }
  bool release_retired(unsigned id) {
    if (!batch_.empty()) throw std::logic_error("release requires a phase boundary");
    const auto found=by_id_.find(id);
    if (found==by_id_.end()) throw std::invalid_argument("unknown retired flow");
    const unsigned slot=found->second;
    if (!sources_[slot].done || sources_[slot].outstanding) return false;
    for (unsigned i=0;i<plans_.size();++i) {
      if (started_[i]) continue;
      for (const auto *deps : {&plans_[i].flow.wait_complete, &plans_[i].flow.wait_retire})
        if (std::find(deps->begin(),deps->end(),id)!=deps->end()) return false;
    }
    by_id_.erase(found);
    periods_.clear();
    plans_[slot]=Plan{};
    free_slots_.push_back(slot);
    return true;
  }
  void admit(Tick now) {
    std::set<unsigned> busy;
    for (unsigned i = 0; i < plans_.size(); ++i)
      if (started_[i] && !sources_[i].done)
        busy.insert(plans_[i].flow.source);
    std::vector<unsigned> waiting;
    for (unsigned i=0;i<plans_.size();++i) if (!started_[i]) waiting.push_back(i);
    std::sort(waiting.begin(),waiting.end(),[this](unsigned a,unsigned b) {
      return plans_[a].generation<plans_[b].generation;
    });
    for (unsigned i : waiting) {
      const auto &f = plans_[i].flow;
      if (started_[i] || busy.count(f.source)) continue;
      // Per-source FIFO: a blocked head also blocks younger submissions.
      busy.insert(f.source);
      bool ready = true;
      for (unsigned id : f.wait_complete) ready &= completed_[by_id_.at(id)];
      for (unsigned id : f.wait_retire) ready &= sources_[by_id_.at(id)].done;
      if (!ready) continue;
      started_[i] = true;
      push(Event{1, std::max(now, f.release), 0, f.id, f.source, f.source, 0, 0, 0});
    }
  }
  void push(Event e) {
    e.seq = sequence_++;
    heap_.push(e);
  }
  void Build() override {
    unsigned n = (nodes(config_)+config_.routers_per_child-1)/config_.routers_per_child;
    SetObjectCapacity(n * 3);
    for (unsigned i = 0; i < n; ++i) {
      auto *in = AddInnerQueue(std::make_shared<gfsim::SimQueue<Request>>(
          "dispatch_" + std::to_string(i)));
      auto *out = AddInnerQueue(std::make_shared<gfsim::SimQueue<Reply>>(
          "result_" + std::to_string(i)));
      in->InitMaxSize(1);
      out->InitMaxSize(1);
      requests_.push_back(BindOutput(in));
      replies_.push_back(BindInput(out));
      auto child=std::make_shared<Node>(i, in, out, config_, plans_);
      if (config_.fold_credit_periods) routers_.push_back(child.get());
      AddSubmodule(std::move(child));
    }
    BuildInnerQueues();
    BuildChildren();
  }
  void Work() override {
    // Root owns the heap and source state. Children receive value snapshots.
    // Unique source and node per batch make all proposals independent.
    if (!batch_.empty()) {
      bool ready = true;
      for (const auto &e : batch_)
        ready &= !replies_[e.node/config_.routers_per_child]->Empty();
      if (ready) {
        for (const auto &e : batch_) {
          const auto r = replies_[e.node/config_.routers_per_child]->Front();
          credit_commit(*r);
          const bool was_done = sources_[r->plan].done;
          sources_[r->plan] = r->source;
          completed_[r->plan] = std::none_of(
              r->source.remaining.begin(), r->source.remaining.end(),
              [](bool b) { return b; });
          if (!was_done && r->source.done)
            --occupancy_[r->event.source];
          if (config_.record_events || (config_.record_flow_milestones &&
              (r->event.kind==1 || r->event.kind==5 || r->event.kind==6)))
            result.events.push_back(r->event);
          result.model_time = r->event.time;
          result.read_bytes += r->read;
          result.write_bytes += r->write;
          result.link_bytes += r->link;
          for (auto generated : r->generated)
            push(generated);
          replies_[e.node/config_.routers_per_child]->Pop();
          GetSim()->MarkProgress();
        }
        batch_.clear();
        admit(result.model_time);
      }
    } else if (!heap_.empty()) {
      std::set<unsigned> sources, nodes;
      Tick time = heap_.top().time;
      while (!heap_.empty() && heap_.top().time == time) {
        const Event e = heap_.top();
        if (requests_[e.node/config_.routers_per_child]->Full())
          break;
        bool boundary = e.kind == 5 || e.kind == 6 ||
          (config_.input_depth_flits && (e.kind==3 || e.kind==4 || e.kind==9));
        if (!batch_.empty() && (reference_ || boundary ||
                                sources.count(e.source) || nodes.count(e.node/config_.routers_per_child)))
          break;
        heap_.pop();
        batch_.push_back(e);
        sources.insert(e.source);
        nodes.insert(e.node/config_.routers_per_child);
        if (boundary || reference_)
          break;
      }
      if (batch_.empty()) {
        WorkChildren();
        return;
      }
      ++result.batches;
      result.max_batch = std::max<Tick>(result.max_batch, batch_.size());
      if (batch_.size() > 1)
        ++result.multi_event_batches;
      for (const auto &e : batch_) {
        unsigned p = by_id_.at(e.id);
        auto request = std::make_shared<Request>();
        request->event = e;
        request->plan = p;
        request->source = sources_[p];
        if (e.kind==3 && config_.input_depth_flits)
          request->credit=credits_[{e.node,e.direction}]<config_.input_depth_flits;
        requests_[e.node/config_.routers_per_child]->Write(std::move(request));
        GetSim()->MarkProgress();
      }
    }
    WorkChildren();
  }
  void Xfer() override {
    AdvanceInnerQueues();
    XferChildren();
  }
  void Reset() override {
    ResetInnerQueues();
    ResetChildren();
    result = Result{};
    heap_ = decltype(heap_){};
    batch_.clear();
    sequence_ = 0; credits_.clear(); held_.clear(); last_credit_progress_=0;
    periods_.clear(); next_probe_=0;
    sources_.assign(plans_.size(), SourceState{});
    by_id_.clear();
    started_.assign(plans_.size(), true);
    completed_.assign(plans_.size(), false);
    occupancy_.assign(nodes(config_), 0);
    for (unsigned i = 0; i < plans_.size(); ++i) {
      const auto &p = plans_[i];
      sources_[i].remaining = p.targets;
      by_id_[p.flow.id] = i;
      ++occupancy_[p.flow.source];
      push(Event{1, 0, 0, p.flow.id, p.flow.source, p.flow.source, 0, 0, 0});
    }
  }
  void ReportStat() override {}
  void fold_period(Tick limit) {
    if (!config_.fold_credit_periods || !batch_.empty() || heap_.empty() ||
        heap_.top().time<next_probe_) return;
    const Tick stride=8*std::max<std::size_t>(1,config_.calendar.size());
    const Tick now=heap_.top().time/stride*stride;
    if (now>std::numeric_limits<Tick>::max()-stride) return;
    next_probe_=now+stride;
    if (result.model_time>=now || now<=last_credit_progress_) return;

    Snapshot current{now,sequence_,result.link_bytes,result.credit_stalls,
                     result.calendar_stalls,result.batches,result.multi_event_batches,{}, {}};
    auto &anchor=current.source_flit;
    auto &key=current.key;
    anchor.resize(plans_.size());
    for (unsigned i=0;i<plans_.size();++i) {
      if (!started_[i] || sources_[i].done) continue;
      const auto &flow=plans_[i].flow;
      anchor[i]=(flow.nbytes-1)/52+1;
    }
    std::vector<Event> events;
    Tick cutoff=limit;
    auto pending=heap_;
    while (!pending.empty()) {
      const Event e=pending.top(); pending.pop();
      events.push_back(e);
      if (e.kind==1) {
        if (e.time<=now) return;
        cutoff=std::min(cutoff,e.time-1);
      } else if (e.kind==2 || e.kind==3 || e.kind==4 || e.kind==9) {
        if (e.node==e.source) {
          auto &at=anchor[by_id_.at(e.id)];
          at=std::min(at,e.flit);
        }
      } else return; // Never fold through a destination or a retirement.
    }
    const auto timer=[now](Tick t) { return t>=now?1+t-now:0; };
    key.insert(key.end(),{now-last_credit_progress_,now-result.model_time,
                          result.read_bytes,result.write_bytes});
    for (unsigned i=0;i<plans_.size();++i) {
      const auto &s=sources_[i];
      key.insert(key.end(),{started_[i],s.done,s.outstanding,s.roots});
      if (!started_[i] || s.done) continue;
      // A fork can leave some destinations ahead of others. Match each
      // receiver's progress independently before treating a period as equal.
      for (unsigned target:plans_[i].flow.targets) {
        if (target==plans_[i].flow.source) continue; // zero-hop delivery
        const auto &node=routers_.at(target/config_.routers_per_child)->state(target);
        const bool live=i<node.generation.size() && node.generation[i]==plans_[i].generation;
        key.insert(key.end(),{s.remaining[target],live,(live?node.received[i]:0)-anchor[i]});
      }
    }
    for (unsigned r:used_routers_) {
      const auto &s=routers_.at(r/config_.routers_per_child)->state(r);
      key.insert(key.end(),{timer(s.ejection),timer(s.write)});
      for (unsigned d=0;d<Ports;++d)
        key.insert(key.end(),{timer(s.link[d]),s.link[d]>=now?s.link_used[d]:0});
    }
    // A held flit contributes one receive credit. The ordered keys and the
    // output-consumer counts therefore also describe the credit pool exactly.
    key.push_back(held_.size());
    for (const auto &h:held_) {
      unsigned id,node; Tick flit;
      std::tie(id,node,flit)=h.first;
      key.insert(key.end(),{id,node,flit-anchor[by_id_.at(id)],
                            h.second.input.first,h.second.input.second,h.second.remaining});
    }
    // Match sequence age as well as sorted order so future milestones keep
    // their native identity when the global generation counter is advanced.
    for (const auto &e:events)
      if (e.kind!=1) key.insert(key.end(),{e.time-now,e.kind,e.id,e.node,
                                        e.flit-anchor[by_id_.at(e.id)],e.direction,
                                        sequence_-e.seq});
    for (auto old=periods_.rbegin();old!=periods_.rend();++old) {
      if (old->key!=key) continue;
      const Tick period=now-old->time;
      Tick repeats=(cutoff-now)/period;
      bool advancing=false;
      std::vector<Tick> progress(anchor.size());
      for (unsigned i=0;i<anchor.size();++i) {
        if (anchor[i]<old->source_flit[i]) { repeats=0; break; }
        progress[i]=anchor[i]-old->source_flit[i];
        if (!progress[i]) continue;
        advancing=true;
        const Tick total=(plans_[i].flow.nbytes-1)/52+1;
        // Leave a full guarded final flit in the native transition loop.
        repeats=std::min(repeats,anchor[i]<total?(total-1-anchor[i])/progress[i]:0);
      }
      if (!repeats || !advancing) continue;
      const Tick jump=period*repeats;
      const Tick sequenced=(sequence_-old->sequence)*repeats;
      for (auto &n:progress) n*=repeats;
      for (unsigned r:used_routers_) {
        auto &s=routers_.at(r/config_.routers_per_child)->state(r);
        if (s.ejection>=now) s.ejection+=jump;
        if (s.write>=now) s.write+=jump;
        for (auto &t:s.link) if (t>=now) t+=jump;
      }
      for (unsigned i=0;i<progress.size();++i) if (progress[i])
        for (unsigned target:plans_[i].flow.targets) {
          if (target==plans_[i].flow.source) continue;
          auto &s=routers_.at(target/config_.routers_per_child)->state(target);
          if (i<s.generation.size() && s.generation[i]==plans_[i].generation)
            s.received[i]+=progress[i];
        }
      decltype(held_) moved;
      for (const auto &h:held_) {
        unsigned id,node; Tick flit;
        std::tie(id,node,flit)=h.first;
        moved.emplace(FlitKey{id,node,flit+progress[by_id_.at(id)]},h.second);
      }
      held_.swap(moved);
      heap_={};
      for (auto &e:events) {
        if (e.kind!=1) {
          e.time+=jump;
          e.flit+=progress[by_id_.at(e.id)];
          e.seq+=sequenced;
        }
        heap_.push(e);
      }
      result.model_time+=jump;
      sequence_+=sequenced;
      last_credit_progress_+=jump;
      result.link_bytes+=(current.link_bytes-old->link_bytes)*repeats;
      result.credit_stalls+=(current.credit_stalls-old->credit_stalls)*repeats;
      result.calendar_stalls+=(current.calendar_stalls-old->calendar_stalls)*repeats;
      result.batches+=(current.batches-old->batches)*repeats;
      result.multi_event_batches+=(current.multi_event_batches-old->multi_event_batches)*repeats;
      result.skipped_credit_cycles+=jump;
      ++result.credit_folds;
      periods_.clear();
      next_probe_=now+jump;
      return;
    }
    if (periods_.size()==16) periods_.pop_front();
    periods_.push_back(std::move(current));
  }
  bool pending(Tick limit) const {
    return !batch_.empty() || (!heap_.empty() && heap_.top().time <= limit);
  }
  Tick next_event_time() const {
    if (!batch_.empty()) return batch_.front().time;
    return heap_.empty() ? std::numeric_limits<Tick>::max() : heap_.top().time;
  }
  bool done() const {
    return heap_.empty() && batch_.empty() &&
      std::all_of(sources_.begin(), sources_.end(), [](const SourceState &s) { return s.done; });
  }
  void check_complete() const {
    if (!held_.empty()) throw std::logic_error("receive credits not drained");
    for (const auto &c:credits_) if (c.second) throw std::logic_error("occupied receive port after drain");
    for (const auto &s : sources_)
      if (!s.done || s.outstanding)
        throw std::logic_error("incomplete flow at empty event heap");
  }
};
} // namespace
Config hierarchical_config(unsigned cards, unsigned dies, unsigned depth) {
  if (!depth) throw std::invalid_argument("hierarchical system requires finite receive buffers");
  Config c;
  c.cards=cards; c.dies_per_card=dies; c.input_depth_flits=depth; c.routers_per_child=40;
  nodes(c);
  for (unsigned card=0;card<cards;++card) {
    const unsigned base=card*dies*40;
    for (unsigned die=0;die+1<dies;++die) {
      const unsigned a=base+die*40+38,b=a+40;
      c.links.emplace_back(a,b,4,8); c.links.emplace_back(b,a,5,8);
    }
    if (card+1<cards) {
      const unsigned a=base+39,b=a+dies*40;
      c.links.emplace_back(a,b,6,200,7); c.links.emplace_back(b,a,7,200,7);
    }
  }
  // 12 collective + 4 PGAS slots per 16-cycle period, explicitly assumed.
  c.calendar.assign(12,1); c.calendar.insert(c.calendar.end(),4,0);
  return c;
}
std::vector<std::pair<unsigned,unsigned>> tree_route(const Config &c,unsigned source,unsigned target) {
  const unsigned n=nodes(c), size=c.rows*c.cols;
  if (source>=n || target>=n) throw std::invalid_argument("route endpoint out of range");
  if (c.rows!=5 || c.cols!=8) throw std::invalid_argument("tree routing requires explicit 5x8 die");
  std::vector<int> parent(n,-1);
  std::queue<unsigned> pending; pending.push(source); parent[source]=int(source);
  while (!pending.empty() && parent[target]<0) {
    const unsigned at=pending.front(); pending.pop();
    for (unsigned d=0;d<Ports;++d) {
      // Local comb spine is gateway column 6. Horizontal teeth include every
      // router. Vertical edges away from the spine are physical but not used.
      if ((d==0 || d==3) && (at%size)%c.cols!=6) continue;
      try {
        const unsigned next=link_at(at,d,c).target;
        if (parent[next]>=0) continue;
        parent[next]=int(at); pending.push(next);
      } catch (const std::invalid_argument &) {}
    }
  }
  if (parent[target]<0) throw std::invalid_argument("disconnected route");
  std::vector<std::pair<unsigned,unsigned>> path;
  for (unsigned at=target;at!=source;at=unsigned(parent[at]))
    path.emplace_back(unsigned(parent[at]),at);
  std::reverse(path.begin(),path.end());
  return path;
}
struct System::Impl {
  gfsim::SimSystem system;
  std::shared_ptr<Root> root;
  Tick cursor = 0;
  bool fold_credit_periods;
  Impl(const Config &config, unsigned workers, bool reference_serial)
      : fold_credit_periods(config.fold_credit_periods) {
    validate(config, {});
    if (!config.source_queue_depth || !config.max_flows || !config.routers_per_child)
      throw std::invalid_argument("capacities must be positive");
    const auto begin = std::chrono::steady_clock::now();
    root = std::make_shared<Root>(&system, config, std::vector<Plan>{}, reference_serial);
    system.AddModule(root);
    if (workers) {
      system.SetWorkerCount(workers);
      system.SetParallelChildren(root.get());
    }
    system.Build();
    root->result.build_seconds = std::chrono::duration<double>(
      std::chrono::steady_clock::now() - begin).count();
  }
};
System::System(const Config &c, unsigned workers, bool reference)
    : impl_(new Impl(c, workers, reference)) {}
System::~System() = default;
bool System::submit(const Flow &f) { return impl_->root->submit(f, impl_->cursor); }
bool System::can_submit(unsigned source) const { return impl_->root->can_submit(source); }
bool System::release_retired(unsigned id) { return impl_->root->release_retired(id); }
std::vector<Event> System::take_events() {
  std::vector<Event> events;
  events.swap(impl_->root->result.events);
  return events;
}
void System::advance_until(Tick time) {
  if (time < impl_->cursor) throw std::invalid_argument("time reversal");
  const auto begin = std::chrono::steady_clock::now();
  if (impl_->fold_credit_periods) {
    while (impl_->root->pending(time)) {
      impl_->root->fold_period(time);
      if (impl_->root->pending(time)) impl_->system.Step();
    }
  } else {
    while (impl_->root->pending(time)) impl_->system.Step();
  }
  impl_->cursor = time;
  impl_->root->result.execution_steps = impl_->system.Cycles();
  impl_->root->result.run_seconds += std::chrono::duration<double>(
    std::chrono::steady_clock::now() - begin).count();
}
Tick System::next_event_time() const { return impl_->root->next_event_time(); }
void System::drain() {
  const Tick previous = impl_->cursor;
  advance_until(std::numeric_limits<Tick>::max());
  impl_->cursor = std::max(previous, impl_->root->result.model_time);
  if (!done()) throw std::logic_error("blocked flow at empty event heap");
  impl_->root->check_complete();
}
bool System::done() const { return impl_->root->done(); }
const Result &System::result() const { return impl_->root->result; }
Result simulate(const Config &config, const std::vector<Flow> &flows,
                unsigned workers, bool reference_serial) {
  System system(config, workers, reference_serial);
  // Preserve the original source-ordered initial admission contract.
  auto ordered = flows;
  std::stable_sort(ordered.begin(), ordered.end(), [](const Flow &a, const Flow &b) {
    return a.source < b.source;
  });
  for (const auto &f : ordered)
    if (!system.submit(f)) throw std::length_error("source submission queue full");
  system.drain();
  return system.result();
}
} // namespace wse_parallel
