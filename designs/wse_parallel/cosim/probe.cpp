// Real SSM + persistent native WSE execution for explicit diagnostic run bundles.
#include "superscalar_npu_core.h"
#include "soc_intf.h"
#include "wse_parallel/model.hpp"
#include "MInst.h"
#include "paged_storage.hpp"
#include "local_address_soc.hpp"
#include <libelf.h>
#include <algorithm>
#include <array>
#include <cstring>
#include <cmath>
#include <chrono>
#include <functional>
#include <limits>
#include <sstream>
#include <fstream>
#include <iostream>
#include <iterator>
#include <map>
#include <queue>
#include <set>
#include <stdexcept>
#include <vector>

using Tick = uint64_t;
using Key = std::pair<uint32_t, uint32_t>;
void require(bool value, const char *why) {
  if (!value) throw std::runtime_error(why);
}
std::vector<uint8_t> readFile(const std::string &path) {
  std::ifstream in(path, std::ios::binary);
  require(in.good(), "missing input file");
  return std::vector<uint8_t>(std::istreambuf_iterator<char>(in), {});
}
struct Image {
  std::vector<std::vector<uint8_t>> data;
  std::vector<core_segment_t> segments;
  uint64_t entry;
  explicit Image(const std::string &path) {
    const auto bytes = readFile(path);
    require(bytes.size() >= sizeof(Elf64_Ehdr), "short ELF");
    Elf64_Ehdr header;
    std::memcpy(&header, bytes.data(), sizeof(header));
    require(std::memcmp(header.e_ident, ELFMAG, SELFMAG) == 0 &&
            header.e_ident[EI_CLASS] == ELFCLASS64 && header.e_ident[EI_DATA] == ELFDATA2LSB,
            "requires little-endian ELF64");
    require(header.e_phentsize == sizeof(Elf64_Phdr), "bad program-header size");
    entry = header.e_entry;
    for (unsigned i = 0; i < header.e_phnum; ++i) {
      const auto off = header.e_phoff + i * sizeof(Elf64_Phdr);
      require(off <= bytes.size() && sizeof(Elf64_Phdr) <= bytes.size()-off, "bad program header");
      Elf64_Phdr ph;
      std::memcpy(&ph, bytes.data()+off, sizeof(ph));
      if (ph.p_type != PT_LOAD) continue;
      require(ph.p_filesz <= ph.p_memsz && ph.p_offset <= bytes.size() &&
              ph.p_filesz <= bytes.size()-ph.p_offset && ph.p_memsz <= 90000000, "bad load range");
      data.emplace_back(ph.p_memsz, 0);
      std::copy_n(bytes.data()+ph.p_offset, ph.p_filesz, data.back().data());
      core_segment_t segment;
      segment.addr = ph.p_vaddr;
      segment.size = ph.p_memsz;
      segment.data = data.back().data();
      segments.push_back(segment);
    }
  }
  core_image_t view() const {
    core_image_t image;
    image.entry_pc = entry;
    image.count = static_cast<uint32_t>(segments.size());
    image.segments = segments.data();
    return image;
  }
};

class TimedSoc final : public soc_intf {
  static constexpr uint64_t WaitAddress=0x1000a000, CompleteAddress=0x1000a004;
  struct Operation {
    unsigned core=0;
    std::vector<unsigned> dependencies, copies;
    bool started=false,complete=false;
  };
  struct Region { uint64_t begin,end; unsigned router; std::string tier; };
  struct Check { uint64_t address; std::vector<uint8_t> expected; double fp32_absolute_tolerance; };
  struct CopyTarget {
    uint64_t address;
    unsigned router;
    Tick commit=0;
    bool visible=false;
    CopyTarget(uint64_t a,unsigned r):address(a),router(r) {}
  };
  struct Copy {
    unsigned producer=0, source=0, priority=0;
    uint64_t address=0;
    uint32_t bytes=0;
    Tick read_ready=0;
    unsigned flow=0;
    std::vector<CopyTarget> targets;
    std::vector<uint8_t> data;
    bool complete=false;
  };
  bool hierarchical_;
  unsigned core_count_;
  std::vector<unsigned> core_routers_;
  std::vector<Region> regions_;
  std::map<unsigned,Operation> operations_;
  std::map<unsigned,Check> checks_;
  std::vector<Copy> copies_;
  std::map<unsigned,unsigned> copy_flows_;
  unsigned unfinished_copies_ = 0;
  std::vector<unsigned> active_op_;
  std::map<std::pair<unsigned,unsigned>,std::vector<std::pair<unsigned,unsigned>>> routes_;
  std::map<unsigned,uint64_t> hbm_free_units_;
  static wse_parallel::Config network_config(const std::string &bundle) {
    std::ifstream file(bundle+"/topology.txt"); std::string type;
    if (!(file>>type)) return wse_parallel::Config{1,3,1};
    require(type=="wse8-line-comb-v1","unknown physical topology");
    return wse_parallel::hierarchical_config();
  }
  unsigned core_router(unsigned id) const { return core_routers_.at(id); }
  const Region *region(uint64_t a) const {
    auto it=std::upper_bound(regions_.begin(),regions_.end(),a,
      [](uint64_t address,const Region &r){return address<r.begin;});
    if(it==regions_.begin()) return nullptr;
    --it;
    return a<it->end?&*it:nullptr;
  }
  unsigned memory_router(uint64_t a,uint32_t size,unsigned id) const {
    if (!hierarchical_) return 2;
    if (gate(a) || a==0x10009000) return core_router(id);
    const auto *r=region(a);
    if(r && size<=r->end-a) return r->router;
    throw std::runtime_error("runtime access outside declared physical allocation: core="+
      std::to_string(id)+" address="+std::to_string(a)+" bytes="+std::to_string(size));
  }
  bool hbm(uint64_t a) const {
    const auto *r=region(a);
    return r && r->tier=="hbm";
  }
  bool gate(uint64_t a) const { return hierarchical_ && (a==WaitAddress || a==CompleteAddress); }
  unsigned gate_id(const std::vector<uint8_t> &bytes) const {
    require(bytes.size()==4,"gate ABI requires uint32 operation ID");
    uint32_t id; std::memcpy(&id,bytes.data(),4); return id;
  }

  struct Txn {
    soc_send_msg_t msg;
    std::vector<uint8_t> data;
    Tick accepted = 0, ready = 0, service_start = 0;
    uint64_t bandwidth_start_units=0, bandwidth_end_units=0;
    unsigned response_flow = 0;
    bool responded = false, waiting = false, committed = false;
    unsigned op = 0;
  };
  wse_parallel::Config network_config_;
  wse_parallel::System network_;
  wse_decode::PagedStorage memory_{64u << 20};
  std::array<uint8_t, 4> finisher_{};
  std::map<Key, Txn> pending_;
  using Service = std::pair<Tick, Key>;
  std::priority_queue<Service, std::vector<Service>, std::greater<Service>> future_service_;
  // Sorted by the same transaction key as pending_, including retries.
  std::set<Key> ready_service_;
  std::map<unsigned, std::pair<Key, bool>> flows_;
  unsigned next_flow_ = 1;
  std::map<unsigned,Tick> port_free_;
  Tick latency_;
  Tick service_wake_ = std::numeric_limits<Tick>::max();
  std::array<uint8_t,8> gate_memory_{};
  const bool record_system_trace_;
  std::ofstream events_;
  uint8_t *special_address(uint64_t a, uint32_t size) {
    if (gate(a) && size==4) return gate_memory_.data()+(a-WaitAddress);
    if (a == 0x10009000 && size <= 4) return finisher_.data();
    return nullptr;
  }
  bool valid_address(uint64_t a, uint32_t size) {
    if(special_address(a,size)) return true;
    return memory_.contains(a,size) && !(a<0x10010000 && a+size>0x10000000);
  }
  bool read_storage(uint64_t a, void *data, uint32_t size) {
    if(!data || !valid_address(a,size)) return false;
    if(auto *p=special_address(a,size)) { std::memcpy(data,p,size); return true; }
    return memory_.read(a,data,size);
  }
  bool write_storage(uint64_t a, const void *data, uint32_t size, const uint64_t *mask=nullptr) {
    if(!data || !valid_address(a,size)) return false;
    if(auto *p=special_address(a,size)) {
      const auto *bytes=static_cast<const uint8_t *>(data);
      for(unsigned i=0;i<size;++i) if(!mask || ((mask[i/64]>>(i%64))&1)) p[i]=bytes[i];
      return true;
    }
    return memory_.write(a,data,size,mask);
  }
  bool launch(const Key &key, bool response) {
    auto &t = pending_.at(key);
    const unsigned endpoint = core_router(t.msg.src_id);
    require(t.msg.src_id < core_count_, "unknown logical core");
    const unsigned memory=memory_router(t.msg.addr,t.msg.size,t.msg.src_id);
    const unsigned source = response ? memory : endpoint, dest = response ? endpoint : memory;
    const uint64_t bytes = response ? (t.msg.is_read ? t.msg.size : 16) :
                                     (t.msg.is_read ? 16 : t.msg.size);
    std::vector<std::pair<unsigned,unsigned>> route;
    if (hierarchical_) {
      const auto key=std::make_pair(source,dest);
      auto found=routes_.find(key);
      if(found==routes_.end()) found=routes_.emplace(key,wse_parallel::tree_route(network_config_,source,dest)).first;
      route=found->second;
    }
    else for (unsigned at=source;at!=dest;at=response?at-1:at+1)
      route.emplace_back(at,response?at-1:at+1);
    wse_parallel::Flow f{next_flow_, source, bytes, {dest}, route};
    f.release = now/33 + 1; // next NoC edge: explicit one-edge CDC staging
    if (!network_.submit(f)) return false;
    flows_[next_flow_] = {key, response};
    if (response) t.response_flow = next_flow_;
    ++next_flow_;
    return true;
  }
  bool ready(const Operation &op) const {
    for (unsigned dep:op.dependencies) if (!operations_.at(dep).complete) return false;
    for (unsigned id:op.copies) if (!copies_.at(id).complete) return false;
    return true;
  }
  Tick reserve_sram(unsigned router,uint32_t bytes) {
    const Tick start=std::max(now,port_free_[router]);
    return port_free_[router]=((start+latency_+(uint64_t(bytes)*66+999)/1000+32)/33)*33;
  }
  void copy_event(const char *kind,unsigned id,unsigned router,uint64_t address,Tick done=0) {
    if (!record_system_trace_) return;
    const auto &copy=copies_.at(id);
    events_ << "{\"kind\":\"" << kind << "\",\"tick\":" << now
            << ",\"copy_id\":" << id << ",\"router\":" << router
            << ",\"address\":" << address << ",\"bytes\":" << copy.bytes
            << ",\"flow_id\":" << copy.flow << ",\"commit_tick\":" << done << "}\n";
  }
  void progress_copies() {
    if (!unfinished_copies_) return;
    for (unsigned id=0;id<copies_.size();++id) {
      auto &copy=copies_[id];
      if (copy.complete) continue;
      if (!copy.read_ready) {
        if (copy.producer && !operations_.at(copy.producer).complete) continue;
        copy.read_ready=reserve_sram(copy.source,copy.bytes);
        copy_event("copy_read",id,copy.source,copy.address,copy.read_ready);
      }
      if (!copy.flow) {
        if (copy.read_ready>now) {
          service_wake_=std::min(service_wake_,copy.read_ready);
          continue;
        }
        if (copy.data.empty()) {
          copy.data.resize(copy.bytes);
          require(read_storage(copy.address,copy.data.data(),copy.bytes),"copy source range");
        }
        if (!network_.can_submit(copy.source)) continue;
        std::vector<unsigned> destinations;
        std::set<std::pair<unsigned,unsigned>> edges;
        for (const auto &target:copy.targets) {
          destinations.push_back(target.router);
          const auto path=wse_parallel::tree_route(network_config_,copy.source,target.router);
          edges.insert(path.begin(),path.end());
        }
        wse_parallel::Flow f{next_flow_,copy.source,copy.bytes,destinations,{edges.begin(),edges.end()}};
        f.release=now/33+1;
        f.traffic_class=copy.priority;
        require(network_.submit(f),"copy flow admission");
        copy.flow=next_flow_++;
        copy_flows_.emplace(copy.flow,id);
        copy_event("copy_send",id,copy.source,copy.address,f.release*33);
      }
      bool done=true;
      for (auto &target:copy.targets) {
        if (!target.visible && target.commit && target.commit<=now) {
          require(write_storage(target.address,copy.data.data(),copy.bytes),"copy target range");
          target.visible=true;
          copy_event("copy_visible",id,target.router,target.address);
        }
        if (target.visible) continue;
        done=false;
        if (target.commit) service_wake_=std::min(service_wake_,target.commit);
      }
      if (done) {
        copy.complete=true;
        --unfinished_copies_;
        // A gate processed earlier on this edge may now be runnable.
        service_wake_=std::min(service_wake_,now+33);
      }
    }
  }
public:
  Tick now = 0;
  bool loading = true;
  uint64_t sent = 0, received = 0, pv_runtime_writes = 0;
  uint64_t xfer_calls = 0;
  Tick next_tick() const {
    const Tick event = network_.next_event_time();
    const Tick network = event > std::numeric_limits<Tick>::max()/33
      ? std::numeric_limits<Tick>::max() : event*33;
    return std::min(network,service_wake_);
  }
  void sleeping_candidates(std::vector<bool>& asleep) const {
    std::fill(asleep.begin(), asleep.end(), false);
    std::vector<unsigned> outstanding(asleep.size(), 0);
    for (const auto& item : pending_) {
      const auto& transaction = item.second;
      const unsigned core = transaction.msg.src_id;
      ++outstanding.at(core);
      if (gate(transaction.msg.addr) && transaction.msg.addr == WaitAddress &&
          transaction.waiting && !transaction.responded) asleep.at(core) = true;
    }
    for (unsigned core = 0; core < asleep.size(); ++core)
      asleep[core] = asleep[core] && outstanding[core] == 1;
  }
  unsigned active_operation(unsigned core) const { return active_op_.at(core); }
  void validate_alias(const wse_decode::LocalAddressSoc::Alias &a, unsigned core) const {
    if (a.kind == "control") {
      require(a.logical==WaitAddress && a.physical==WaitAddress && a.bytes==8,
              "private map control range differs from the gate ABI");
      return;
    }
    if (a.kind=="shared" && a.logical==0x10009000 && a.physical==a.logical && a.bytes==4)
      return; // Explicit shared finisher register, not ordinary SRAM.
    const auto *r=region(a.physical);
    require(r && a.bytes<=r->end-a.physical,"address alias outside declared physical region");
    if (a.kind=="private")
      require(r->tier=="sram" && r->router==core_router(core),"private alias routed to another core");
  }
  TimedSoc(unsigned workers, Tick latency, const std::string &output,const std::string &bundle,unsigned count)
      : hierarchical_(bool(std::ifstream(bundle+"/topology.txt"))),core_count_(count),active_op_(count),
        network_config_(network_config(bundle)),network_(network_config_, workers), latency_(latency),
        record_system_trace_(!getenv("WSE_PROBE_DISABLE_SYSTEM_TRACE")) {
    if (record_system_trace_) {
      events_.open(output);
      require(events_.good(), "cannot open event output");
    }
    core_routers_.resize(count);
    for(unsigned id=0;id<count;++id) core_routers_[id]=hierarchical_?id*160:id;
    std::ifstream core_map(bundle+"/core_routes.tsv");
    if(core_map) {
      std::set<unsigned> identities, endpoints;
      unsigned id,node;
      while(core_map>>id>>node) {
        require(id<count && node<1280 && node%40<34 &&
                identities.insert(id).second && endpoints.insert(node).second,
                "invalid or duplicate physical core route");
        core_routers_[id]=node;
      }
      require(core_map.eof() && identities.size()==count,"incomplete core route map");
    } else require(!hierarchical_ || count==8,"non-default core count requires physical core routes");
    std::ifstream backing_file(bundle+"/backing_bytes.txt");
    if(backing_file) {
      uint64_t bytes=0; std::string extra;
      require(bool(backing_file>>bytes) && !(backing_file>>extra) &&
              bytes >= (64ull<<20) && bytes <= (2ull<<40) &&
              bytes % (64ull<<20) == 0,"invalid finite functional backing");
      memory_.resize(bytes);
    }
    if (!hierarchical_) {
      require(!std::ifstream(bundle+"/generated_memory.tsv") &&
              !std::ifstream(bundle+"/core0/generated_memory.tsv"),
              "generated tensors require the physical EP8 placement path");
      return;
    }
    require(count<=1088,"physical core count exceeds eight cards");
    std::ifstream regions(bundle+"/regions.tsv"); uint64_t begin,bytes; unsigned router;
    std::string tier;
    while (regions>>begin>>bytes>>router>>tier) {
      require(bytes && begin+bytes<=memory_.size() && router<1280,"region bounds");
      require(!(begin<0x10010000 && begin+bytes>0x10000000),"region overlaps reserved native MMIO page");
      require(tier=="sram" || tier=="hbm","unknown storage tier");
      regions_.push_back({begin,begin+bytes,router,tier});
    }
    require(regions.eof() && !regions_.empty(),"missing region placement");
    std::sort(regions_.begin(),regions_.end(),[](const Region&a,const Region&b){return a.begin<b.begin;});
    for(size_t i=1;i<regions_.size();++i) require(regions_[i-1].end<=regions_[i].begin,"overlapping placements");
    std::ifstream generators(bundle+"/generated_memory.tsv");
    if(generators) {
      uint64_t seed; std::string kind;
      while(generators>>begin>>bytes>>seed>>kind) {
        require(bytes && memory_.contains(begin,bytes),"synthetic tensor address bounds");
        for(uint64_t cursor=begin;cursor<begin+bytes;) {
          const auto *r=region(cursor);
          require(r,"synthetic tensor outside physical allocation");
          cursor=std::min(begin+bytes,r->end);
        }
        memory_.add_generated({begin,bytes,seed,wse_decode::PagedStorage::parse_kind(kind)});
      }
      require(generators.eof(),"malformed synthetic tensor descriptor");
    }
    std::ifstream schedule(bundle+"/schedule.tsv"); unsigned id,core,dep; std::string line;
    while (std::getline(schedule,line)) {
      std::istringstream in(line); require(bool(in>>id>>core) && id && core<count,"schedule identity");
      Operation op; op.core=core;
      while(in>>dep) { require(operations_.count(dep),"noncausal schedule dependency"); op.dependencies.push_back(dep); }
      require(in.eof() && operations_.emplace(id,op).second,"invalid schedule record");
    }
    require(!operations_.empty(),"empty schedule");
    std::ifstream checks(bundle+"/decision_checks.tsv"); std::string filename;
    while (std::getline(checks,line)) {
      std::istringstream in(line);
      require(bool(in>>id>>begin>>filename) && operations_.count(id) &&
              filename.find('/')==std::string::npos,"invalid decision check");
      auto expected=readFile(bundle+"/"+filename);
      require(valid_address(begin,expected.size()),"decision check address");
      double tolerance=0;
      in >> std::ws;
      if (!in.eof()) {
        require(bool(in>>tolerance) && std::isfinite(tolerance) &&
                tolerance>0 && tolerance<=1e-3 && expected.size()%sizeof(float)==0,
                "invalid FP32 decision tolerance");
        in >> std::ws;
        require(in.eof(),"extra fields in decision check");
      }
      require(checks_.emplace(id, Check{begin,std::move(expected),tolerance}).second,
              "duplicate decision check");
    }
    require(checks.eof() && !checks_.empty(),"missing device decision check");
    std::ifstream copies(bundle+"/copies.tsv");
    while (std::getline(copies,line)) {
      Copy copy;
      unsigned targets,waiters;
      std::istringstream in(line);
      require(bool(in>>copy.producer>>copy.address>>copy.bytes>>copy.priority>>targets) &&
              copy.bytes && copy.bytes<=65536 && copy.priority<=1 && targets && targets<=136 &&
              (!copy.producer || operations_.count(copy.producer)),"invalid copy descriptor");
      require(valid_address(copy.address,copy.bytes) && region(copy.address) && !hbm(copy.address),
              "copy requires an SRAM source");
      if (copy.producer) {
        copy.source=core_router(operations_.at(copy.producer).core);
        require(memory_router(copy.address,copy.bytes,operations_.at(copy.producer).core)==copy.source,
                "copy source must be local to its producer");
      } else {
        require(copy.bytes<=region(copy.address)->end-copy.address,"copy source crosses regions");
        copy.source=region(copy.address)->router;
      }
      std::set<unsigned> endpoints;
      for (unsigned j=0;j<targets;++j) {
        uint64_t dest;
        require(bool(in>>dest) && valid_address(dest,copy.bytes) && region(dest) &&
                !hbm(dest) && copy.bytes<=region(dest)->end-dest,"invalid copy destination");
        const auto router=region(dest)->router;
        require(router!=copy.source && endpoints.insert(router).second,"duplicate or local copy target");
        copy.targets.emplace_back(dest,router);
      }
      require(bool(in>>waiters) && waiters && waiters<=136,"missing copy consumers");
      for (unsigned j=0;j<waiters;++j) {
        unsigned op;
        require(bool(in>>op) && op>copy.producer && operations_.count(op) &&
                endpoints.count(core_router(operations_.at(op).core)),"invalid copy consumer");
        operations_.at(op).copies.push_back(copies_.size());
      }
      std::string extra;
      require(!(in>>extra),"extra copy descriptor fields");
      copies_.push_back(std::move(copy));
    }
    unfinished_copies_=copies_.size();
    if (unfinished_copies_) service_wake_=33;
  }
  void event(const char *kind, Key key, uint64_t address, uint64_t bytes, Tick start = 0) {
    if (!record_system_trace_) return;
    const auto transaction=pending_.find(key);
    events_ << "{\"kind\":\"" << kind << "\",\"tick\":" << now
            << ",\"start_tick\":" << start << ",\"src_id\":" << key.first
            << ",\"txn_id\":" << key.second << ",\"address\":" << address
            << ",\"resource_router\":" << memory_router(address,bytes,key.first)
            << ",\"storage_tier\":\"" << (gate(address)?"doorbell":hbm(address)?"hbm":"sram") << "\""
            << ",\"service_end_tick\":" << (transaction==pending_.end()?0:transaction->second.ready)
            << ",\"bandwidth_start_units\":" << (transaction==pending_.end()?0:transaction->second.bandwidth_start_units)
            << ",\"bandwidth_end_units\":" << (transaction==pending_.end()?0:transaction->second.bandwidth_end_units)
            << ",\"op_index\":" << (transaction==pending_.end()?0:transaction->second.op)
            << ",\"bytes\":" << bytes << ",\"is_read\":"
            << (transaction==pending_.end()?"null":transaction->second.msg.is_read?"true":"false")
            << "}\n";
  }
  bool pv_read(void *data, uint64_t a, uint32_t size) override {
    return read_storage(a,data,size);
  }
  bool pv_write(const void *data, uint64_t a, uint32_t size) override {
    if (!valid_address(a,size) || !data) return false;
    if (!loading) {
      ++pv_runtime_writes;
      event("runtime_pv_write", {0,0}, a, size);
    }
    return write_storage(a,data,size);
  }
  uint64_t get_base_addr(uint32_t) override { return 0; }
  uint32_t get_port_id(uint64_t a) override { return (a/64)%2; }
  bool can_send_req(const soc_send_msg_t &m) override {
    const auto first=pending_.lower_bound({m.src_id,0});
    const auto last=pending_.upper_bound({m.src_id,UINT32_MAX});
    const auto owned=std::distance(first,last);
    return m.src_id<core_count_ && network_.can_submit(core_router(m.src_id)) &&
      pending_.size()<(hierarchical_?core_count_*16:8) && owned<16 &&
      m.size && m.size<=256 && m.txn_id && m.port_id<2 &&
      valid_address(m.addr,m.size) && !pending_.count({m.src_id,m.txn_id}) &&
      ((m.is_read && m.type==SOC_BUS_OP::RREQ) ||
       (!m.is_read && m.type==SOC_BUS_OP::WDAT && m.data));
  }
  uint32_t send_channel(const soc_send_msg_t &m) override {
    require(can_send_req(m), "send without ready or unsupported message");
    const Key key{m.src_id,m.txn_id};
    Txn t;
    t.msg=m;
    t.msg.data=nullptr;
    t.accepted=now;
    t.op=active_op_[m.src_id];
    if (!m.is_read) {
      const auto *p=static_cast<const uint8_t *>(m.data);
      t.data.assign(p,p+m.size);
    }
    if (gate(m.addr)) {
      require(!m.is_read && m.size==4,"gate must be a scalar write");
      t.op=gate_id(t.data);
      require(operations_.count(t.op) && operations_.at(t.op).core==m.src_id,"gate operation ownership");
    }
    pending_.emplace(key,std::move(t));
    require(launch(key,false), "request admission invariant");
    ++sent;
    event("request",key,m.addr,m.size);
    return m.txn_id;
  }
  uint32_t send_br_channel(const soc_send_msg_t &) override {
    throw std::runtime_error("probe does not implement broadcast");
  }
  bool has_pop_req(const soc_recv_msg_t &m) override {
    for (auto it=pending_.lower_bound({m.src_id,0}); it!=pending_.end() && it->first.first==m.src_id; ++it) {
      const auto &t=it->second;
      if (t.responded && t.msg.port_id==m.port_id &&
          t.msg.is_read==m.is_read && m.type==(m.is_read?SOC_BUS_OP::RDAT:SOC_BUS_OP::WRSP)) return true;
    }
    return false;
  }
  uint32_t recv_channel(soc_recv_msg_t *m) override {
    require(m && has_pop_req(*m), "receive without valid");
    for (auto it=pending_.lower_bound({m->src_id,0});it!=pending_.end() && it->first.first==m->src_id;++it) {
      const auto &t=it->second;
      if (!t.responded || t.msg.port_id!=m->port_id ||
          t.msg.is_read!=m->is_read) continue;
      if (t.msg.is_read) {
        require(m->data && m->size>=t.data.size(), "short response buffer");
        std::memcpy(m->data,t.data.data(),t.data.size());
      }
      m->size=t.msg.size; m->addr=t.msg.addr; m->txn_id=t.msg.txn_id;
      event("response",it->first,m->addr,m->size,t.accepted);
      ++received;
      const auto id=m->txn_id;
      pending_.erase(it);
      return id;
    }
    throw std::logic_error("response vanished");
  }
  // Called once per NoC edge, after all due core Xfer phases. No core callback
  // advances global time. Service and response visibility commit here.
  void xfer() {
    require(now%33==0, "NoC advanced off edge");
    ++xfer_calls;
    network_.advance_until(now/33);
    const auto ev=network_.take_events();
    std::set<unsigned> retirement_candidates;
    for (const auto &e:ev) {
      const auto transfer=copy_flows_.find(e.id);
      if (transfer!=copy_flows_.end()) {
        auto &copy=copies_.at(transfer->second);
        if (e.kind==5) {
          auto target=std::find_if(copy.targets.begin(),copy.targets.end(),
            [&](const CopyTarget &v){return v.router==e.node;});
          require(target!=copy.targets.end() && !target->commit,"unexpected copy delivery");
          target->commit=reserve_sram(target->router,copy.bytes);
          copy_event("copy_arrive",transfer->second,e.node,target->address,target->commit);
        }
        if (e.kind==3 && record_system_trace_)
          events_ << "{\"kind\":\"copy_link\",\"tick\":" << e.time*33
                  << ",\"copy_id\":" << transfer->second << ",\"flow_id\":" << e.id
                  << ",\"router\":" << e.node << ",\"direction\":" << e.direction
                  << ",\"wire_bytes\":" << e.bytes << "}\n";
        if (e.kind==6) {
          retirement_candidates.insert(e.id);
          copy_event("copy_retire",transfer->second,copy.source,copy.address);
        }
        continue;
      }
      const auto mapping=flows_.at(e.id);
      if (e.kind==6) retirement_candidates.insert(e.id);
      if (record_system_trace_ && e.kind==3) {
        events_ << "{\"kind\":\"link\",\"tick\":" << e.time*33
          << ",\"duration_ticks\":33,\"node\":" << e.node << ",\"direction\":" << e.direction
          << ",\"src_id\":" << mapping.first.first << ",\"txn_id\":" << mapping.first.second
          << ",\"flow_id\":" << e.id << ",\"wire_bytes\":" << e.bytes << "}\n";
      }
      if (e.kind!=5) continue;
      auto &t=pending_.at(mapping.first);
      if (mapping.second) { t.responded=true; continue; }
      const unsigned resource=memory_router(t.msg.addr,t.msg.size,t.msg.src_id);
      if(hbm(t.msg.addr)) {
        // Units are tick * (10000 B/ns). The single card bucket is shared by
        // all eight controller ports. Keep fractional ticks until sampling.
        auto &free=hbm_free_units_[resource/160];
        const uint64_t first=std::max(now*10000,free);
        free=first+uint64_t(t.msg.size)*66;
        t.bandwidth_start_units=first; t.bandwidth_end_units=free;
        t.service_start=(first+9999)/10000;
        t.ready=(((free+9999)/10000+13200+32)/33)*33;
      } else {
        const Tick start=(std::max(now,port_free_[resource])+32)/33*33;
        t.service_start=start;
        t.ready=(start+latency_+(uint64_t(t.msg.size)*66+999)/1000+32)/33*33;
        port_free_[resource]=t.ready;
      }
      future_service_.emplace(t.ready,mapping.first);
      event(hbm(t.msg.addr)?"hbm_queued":"sram_queued",mapping.first,t.msg.addr,t.msg.size,t.service_start);
    }
    for (unsigned id:retirement_candidates)
      if (network_.release_retired(id)) { flows_.erase(id); copy_flows_.erase(id); }
    while (!future_service_.empty() && future_service_.top().first<=now) {
      ready_service_.insert(future_service_.top().second);
      future_service_.pop();
    }
    for (auto it=ready_service_.begin();it!=ready_service_.end();) {
      const auto key=*it++;
      auto &t=pending_.at(key);
      if (!t.committed) {
        if (gate(t.msg.addr)) {
          auto &op=operations_.at(t.op);
          if (t.msg.addr==WaitAddress) {
            if (!ready(op)) {
              if (!t.waiting) { event("dependency_wait_begin",key,t.msg.addr,t.msg.size); t.waiting=true; }
              continue;
            }
            require(!op.started && !op.complete,"operation started twice");
            if(t.waiting) event("dependency_wait_end",key,t.msg.addr,t.msg.size);
            op.started=true; active_op_[t.msg.src_id]=t.op;
            event("op_release",key,t.msg.addr,t.msg.size);
          } else {
            require(op.started && !op.complete && active_op_[t.msg.src_id]==t.op,"invalid operation completion");
            if(checks_.count(t.op)) {
              const auto &check=checks_.at(t.op);
              std::vector<uint8_t> actual(check.expected.size());
              require(read_storage(check.address,actual.data(),actual.size()),"decision read address");
              if (check.fp32_absolute_tolerance>0) {
                for (size_t offset=0;offset<actual.size();offset+=sizeof(float)) {
                  float got,want;
                  std::memcpy(&got,actual.data()+offset,sizeof(got));
                  std::memcpy(&want,check.expected.data()+offset,sizeof(want));
                  if (!std::isfinite(got) || !std::isfinite(want) ||
                      std::abs(double(got)-double(want))>check.fp32_absolute_tolerance)
                    throw std::runtime_error("SSM FP32 decision mismatch: op="+std::to_string(t.op)+
                                             " byte_offset="+std::to_string(offset));
                }
              } else {
                const auto mismatch=std::mismatch(check.expected.begin(),check.expected.end(),actual.begin());
                if(mismatch.first!=check.expected.end()) {
                  const auto offset=std::distance(check.expected.begin(),mismatch.first);
                  throw std::runtime_error("SSM device decision mismatch: op="+std::to_string(t.op)+
                    " address="+std::to_string(check.address)+" byte_offset="+std::to_string(offset)+
                    " expected="+std::to_string(*mismatch.first)+" actual="+std::to_string(*mismatch.second));
                }
              }
              event("decision_verified",key,check.address,check.expected.size());
            }
            op.complete=true; active_op_[t.msg.src_id]=0;
            event("op_complete",key,t.msg.addr,t.msg.size);
          }
        }
        if (t.msg.is_read) {
          t.data.resize(t.msg.size);
          require(read_storage(t.msg.addr,t.data.data(),t.msg.size),"timed read address");
        } else require(write_storage(t.msg.addr,t.data.data(),t.msg.size,t.msg.byte_mask),"timed write address");
        t.committed=true;
        event(hbm(t.msg.addr)?"hbm_complete":"sram_complete",key,t.msg.addr,t.msg.size,t.service_start);
      }
      // The bounded response record retains completed data while the network
      // source queue is full. Memory service/visibility is not performed twice.
      if (launch(key,true)) ready_service_.erase(key);
    }
    // Recompute only after an actual network/service event. Blocked gates
    // wake when a producer completes; bounded response retries wake when a
    // network event frees admission. Preserve the original Key iteration
    // order: an earlier key unblocked later in this pass waits one NoC edge.
    service_wake_=future_service_.empty()?std::numeric_limits<Tick>::max():future_service_.top().first;
    for (const auto &key:ready_service_) {
      const auto &t=pending_.at(key);
      if (gate(t.msg.addr) && t.msg.addr==WaitAddress && !t.committed) {
        const auto &op=operations_.at(t.op);
        if (ready(op))
          service_wake_=std::min(service_wake_,now+33);
      }
    }
    progress_copies();
  }
  bool drained() const { return !unfinished_copies_ && pending_.empty() && future_service_.empty() && ready_service_.empty() && network_.done(); }
  bool operations_done() const { return std::all_of(operations_.begin(),operations_.end(),[](const std::pair<const unsigned,Operation> &op){return op.second.complete;}); }
  const wse_parallel::Result &network_stats() const { return network_.result(); }
  uint64_t materialized_bytes() const { return memory_.materialized_bytes(); }
};

int main(int argc,char **argv) {
  try {
    require(argc==6 || argc==7,"usage: wse_ssm_probe BUNDLE OUTPUT_PREFIX LATENCY_TICKS WORKERS CORES [cycle|event|cost-event]");
    const std::string scheduler=argc==7?argv[6]:"cycle";
    require(scheduler=="cycle" || scheduler=="event" || scheduler=="cost-event","unknown scheduler mode");
    const std::string bundle=argv[1], output=argv[2];
    const Tick latency=std::stoull(argv[3]);
    const unsigned count=static_cast<unsigned>(std::stoul(argv[5]));
    require(count>=1 && count<=1088,"invalid physical core instance count");
    TimedSoc soc(static_cast<unsigned>(std::stoul(argv[4])),latency,output+".events.jsonl",bundle,count);
    setenv("GFSIM_CORE_BOOT","baremetal",1);
    setenv("GFSIM_CORE_PMU_REPORT","0",1);
    core_config_t cfg;
    cfg.max_cycles=20000;
    Tick tick_limit=1000000;
    unsigned ulp_tolerance=0;
    double absolute_tolerance=0, relative_tolerance=0;
    std::string scope="scalar_fp32_gemm_probe";
    std::ifstream runtime(bundle+"/runtime.txt");
    std::string option;
    while (runtime >> option) {
      if (option=="max_cycles") runtime >> cfg.max_cycles;
      else if (option=="tick_limit") runtime >> tick_limit;
      else if (option=="ulp_tolerance") runtime >> ulp_tolerance;
      else if (option=="absolute_tolerance") runtime >> absolute_tolerance;
      else if (option=="relative_tolerance") runtime >> relative_tolerance;
      else if (option=="scope") runtime >> scope;
      else throw std::runtime_error("unknown runtime option");
      require(runtime.good() || runtime.eof(),"invalid runtime value");
    }
    require(cfg.max_cycles && tick_limit && ulp_tolerance<=4,"invalid runtime bounds");
    require(std::isfinite(absolute_tolerance) && std::isfinite(relative_tolerance) &&
      absolute_tolerance>=0 && relative_tolerance>=0 && absolute_tolerance<=1e-3 && relative_tolerance<=1e-3,
      "invalid declared FP32 error bounds");
    require(scope.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-")==std::string::npos,"invalid scope");
    cfg.frequency_hz=1650000000;
    const std::vector<std::string> core_overrides={
      "core.soc_enable=true","core.soc_private_external=true","core.threadCount=1","core.stdPeCount=1",
      "core.cube_core_num=1","core.vec_core_num=1","cube.cube_data_check=true",
      "core.wrapper_sram_bytes=100000000","core.soc_random=false"};
    std::ofstream configuration(output+".core_config.json");
    require(configuration.good(),"cannot open core configuration record");
    configuration << "{\"schema_version\":\"wse-core-overrides-1\",\"frequency_hz\":"
      << cfg.frequency_hz << ",\"max_cycles\":" << cfg.max_cycles
      << ",\"logical_instances\":" << count << ",\"boot\":\"baremetal\",\"overrides\":[";
    for(size_t i=0;i<core_overrides.size();++i)
      configuration << (i?",":"") << '"' << core_overrides[i] << '"';
    configuration << "]}\n";
    configuration.close();
    // Declaration order keeps borrowed facades alive during exception unwinding.
    std::vector<std::unique_ptr<wse_decode::LocalAddressSoc>> address_maps(count);
    std::vector<soc_intf *> core_socs(count, &soc);
    std::vector<std::unique_ptr<SuperScalarNpuCore>> cores;
    std::vector<std::vector<uint8_t>> expected;
    std::vector<uint64_t> output_addresses;
    for (unsigned id=0;id<count;++id) {
      const auto dir=bundle+"/core"+std::to_string(id);
      std::ifstream alias_file(dir+"/address_map.tsv");
      if (alias_file) {
        std::string marker; uint32_t operation_offset;
        require(bool(alias_file>>marker>>operation_offset) && marker=="operation_offset", "missing address map operation offset");
        std::vector<wse_decode::LocalAddressSoc::Alias> aliases;
        wse_decode::LocalAddressSoc::Alias row;
        while (alias_file>>row.logical>>row.bytes>>row.physical>>row.kind) {
          soc.validate_alias(row,id);
          aliases.push_back(row);
        }
        require(alias_file.eof(),"malformed explicit address map");
        address_maps[id].reset(new wse_decode::LocalAddressSoc(soc,id,operation_offset,std::move(aliases)));
        core_socs[id]=address_maps[id].get();
      }
      Image image(dir+"/kernel.elf");
      std::ifstream codeSizeFile(dir+"/code_size.txt");
      size_t codeSize=0;
      codeSizeFile >> codeSize;
      require(codeSize && codeSize%4==0 && codeSize<=image.data.at(0).size(),"invalid code extent");
      std::ofstream disassembly(output+".core"+std::to_string(id)+".disassembly.txt");
      for (size_t off=0;off<codeSize;off+=4) {
        uint32_t word=0;
        std::memcpy(&word,image.data[0].data()+off,4);
        superScalar::MInst inst;
        inst.canonicalTileEncoding=true;
        inst.DecodeBin(word,4);
        disassembly << std::hex << image.entry+off << ' ' << word << ' ' << inst.Dump() << '\n';
      }
      expected.push_back(readFile(dir+"/expected.bin"));
      uint64_t output_address=0x22000+id*0x10000;
      std::ifstream output_map(dir+"/output_address.txt");
      if (output_map) require(bool(output_map >> output_address),"invalid output address");
      output_addresses.push_back(output_address);
      std::ifstream memory_map(dir+"/initial_memory.tsv");
      if (memory_map) {
        uint64_t address; std::string filename;
        while (memory_map >> address >> filename) {
          require(filename.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-")==std::string::npos && filename!="." && filename!="..","invalid memory filename");
          const auto bytes=readFile(dir+"/"+filename);
          require(bytes.size()<=UINT32_MAX && core_socs[id]->pv_write(bytes.data(),address,bytes.size()),"initial tensor range");
        }
        require(memory_map.eof(),"malformed initial memory map");
      } else {
        const auto a=readFile(dir+"/a.bin"), b=readFile(dir+"/b.bin");
        require(core_socs[id]->pv_write(a.data(),0x20000+id*0x10000,a.size()) &&
                core_socs[id]->pv_write(b.data(),0x21000+id*0x10000,b.size()),"input load");
      }
      // Explicit concrete-adapter embedding: factory ABI 4 does not expose
      // these knobs. The full source target gfsim_core supplies execution.
      cores.emplace_back(new SuperScalarNpuCore(id,core_socs[id],cfg,core_overrides));
      require(cores.back()->load_image(image.view()),cores.back()->last_error());
    }
    require(core_abi_version()==CORE_INTF_ABI_VERSION,"ABI mismatch");
    require(!(core_capabilities()&CORE_CAP_STUB),"stub rejected");
    soc.loading=false;
    const bool cost_event = scheduler == "cost-event";
    require(!cost_event || !getenv("GFSIM_CORE_TRACE_PREFIX"),
            "cost-event native trace needs global sleep-offset conversion; use system trace");
    std::vector<bool> blocked(count, false), due(count, false);
    std::vector<Tick> sleep_begin(count, 0), skipped(count, 0);
    std::ofstream sleep_trace;
    if (cost_event) sleep_trace.open(output+".sleep.jsonl");
    Tick core_edge=40,noc_edge=33;
    const bool profile_host = getenv("WSE_PROBE_HOST_BY_OP") != nullptr;
    struct HostMeter {
      uint64_t work_ns=0, xfer_ns=0, work_calls=0, xfer_calls=0;
    };
    std::vector<std::map<unsigned,HostMeter>> host_meters(count);
    uint64_t soc_host_ns=0;
    auto active=[&]() { return std::any_of(cores.begin(),cores.end(),
      [](const std::unique_ptr<SuperScalarNpuCore>& core) { return core->can_step(); }); };
    const auto host_begin=std::chrono::steady_clock::now();
    while (active() || !soc.drained()) {
      if (scheduler != "cycle") noc_edge = soc.next_tick();
      if (core_edge <= soc.now) core_edge = (soc.now / 40 + 1) * 40;
      if (cost_event) soc.sleeping_candidates(blocked);
      bool runnable = false;
      for (unsigned id = 0; id < count; ++id) {
        due[id] = cores[id]->can_step() && !blocked[id];
        runnable = runnable || due[id];
        if (blocked[id] && !sleep_begin[id]) sleep_begin[id] = core_edge;
        if (!blocked[id] && sleep_begin[id]) {
          skipped[id] += (core_edge - sleep_begin[id]) / 40;
          sleep_trace << "{\"core\":" << id << ",\"begin_tick\":" << sleep_begin[id]
                      << ",\"end_tick\":" << core_edge << "}\n";
          sleep_begin[id] = 0;
        }
      }
      soc.now=std::min(runnable?core_edge:UINT64_MAX,noc_edge);
      require(soc.now<tick_limit,"probe did not complete and drain");
      const bool core_due=runnable && soc.now==core_edge;
      const bool noc_due=soc.now==noc_edge;
      if (core_due) for (unsigned id = 0; id < count; ++id) if (due[id]) {
        auto& core = cores[id];
        HostMeter *meter = profile_host ? &host_meters[id][soc.active_operation(id)] : nullptr;
        const auto begin = meter ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point();
        core->work();
        if (meter) {
          meter->work_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now()-begin).count();
          ++meter->work_calls;
        }
        require(core->can_step(),core->last_error());
      }
      // SoC Work is empty; all visible service commits occur in SoC Xfer.
      if (core_due) {
        for (unsigned id = 0; id < count; ++id) if (due[id]) {
          auto& core = cores[id];
          HostMeter *meter = profile_host ? &host_meters[id][soc.active_operation(id)] : nullptr;
          const auto begin = meter ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point();
          const auto result = core->xfer();
          if (meter) {
            meter->xfer_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(
              std::chrono::steady_clock::now()-begin).count();
            ++meter->xfer_calls;
          }
          require(result!=CORE_EVENT::ERROR,core->last_error());
          if (core->done() && core->last_event().code!=0) {
            const auto detail=core->last_event();
            throw std::runtime_error("abnormal core stop code="+std::to_string(detail.code)+
              " cycle="+std::to_string(detail.cycle)+" pc="+std::to_string(detail.pc)+
              "; pending transactions retained in trace");
          }
        }
        core_edge+=40;
      }
      if (noc_due) {
        const auto begin = profile_host ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point();
        soc.xfer();
        if (profile_host) soc_host_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::steady_clock::now()-begin).count();
        noc_edge+=33;
      }
    }
    require(soc.operations_done(),"unfinished workload operations");
    const double host_simulation_seconds=std::chrono::duration<double>(
      std::chrono::steady_clock::now()-host_begin).count();
    bool numeric=true;
    uint64_t cycles=0,insts=0,blocks=0;
    std::ofstream summary(output+".summary.json");
    summary << "{\"scope\":\"" << scope << "\",\"ulp_tolerance\":" << ulp_tolerance
      << ",\"absolute_tolerance\":" << absolute_tolerance << ",\"relative_tolerance\":" << relative_tolerance << ",\"cores\":[";
    for (unsigned id=0;id<count;++id) {
      auto& core=*cores[id];
      core_stats_t stats;
      core.get_stats(stats);
      require(core.done() && core.last_event().type==CORE_EVENT::HALT &&
              core.last_event().code==0,"abnormal stop");
      require(stats.retired_insts && stats.retired_blocks,"no real retirement");
      cycles=std::max(cycles,stats.cycles); insts+=stats.retired_insts; blocks+=stats.retired_blocks;
      std::vector<uint8_t> actual(expected[id].size());
      require(core_socs[id]->pv_read(actual.data(),output_addresses[id],actual.size()),"output read");
      std::ofstream raw(output+".core"+std::to_string(id)+".output.bin",std::ios::binary);
      raw.write(reinterpret_cast<const char *>(actual.data()),actual.size());
      bool equal=actual==expected[id];
      double max_absolute_error=0;
      if (!equal) {
        require(actual.size()%4==0,"ULP comparison requires FP32 output");
        equal=true;
        for (size_t off=0;off<actual.size();off+=4) {
          uint32_t a,b; float af,bf;
          std::memcpy(&a,actual.data()+off,4); std::memcpy(&b,expected[id].data()+off,4);
          std::memcpy(&af,&a,4); std::memcpy(&bf,&b,4);
          const uint32_t aa=(a&0x80000000U)?~a:(a^0x80000000U);
          const uint32_t bb=(b&0x80000000U)?~b:(b^0x80000000U);
          const uint64_t distance=aa>bb?uint64_t(aa)-bb:uint64_t(bb)-aa;
          const double error=std::abs(double(af)-double(bf));
          max_absolute_error=std::max(max_absolute_error,error);
          equal &= std::isfinite(af) && std::isfinite(bf) && (af==bf || distance<=ulp_tolerance ||
            error<=absolute_tolerance+relative_tolerance*std::abs(double(bf)));
        }
      }
      numeric &= equal;
      std::ifstream dump_map(bundle+"/core"+std::to_string(id)+"/dump_ranges.tsv");
      uint64_t dump_address, dump_bytes; std::string dump_name;
      while (dump_map >> dump_address >> dump_bytes >> dump_name) {
        require(dump_bytes<=64000000 && dump_name.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-")==std::string::npos,"invalid diagnostic dump range");
        std::vector<uint8_t> bytes(dump_bytes);
        require(core_socs[id]->pv_read(bytes.data(),dump_address,bytes.size()),"dump range outside backing");
        std::ofstream dump(output+".core"+std::to_string(id)+"."+dump_name+".bin",std::ios::binary);
        dump.write(reinterpret_cast<const char*>(bytes.data()),bytes.size());
      }
      if (id) summary << ',';
      summary << "{\"id\":" << id << ",\"cycles\":" << stats.cycles
              << ",\"max_absolute_error\":" << max_absolute_error
              << ",\"retired_insts\":" << stats.retired_insts
              << ",\"retired_blocks\":" << stats.retired_blocks << '}';
    }
    summary << "],\"numeric_equal\":" << (numeric?"true":"false")
      << ",\"cycles\":" << cycles << ",\"retired_insts\":" << insts
      << ",\"retired_blocks\":" << blocks << ",\"stop_code\":0"
      << ",\"model_ticks\":" << soc.now << ",\"tick_ns\":\"1/66\",\"sent\":" << soc.sent
      << ",\"received\":" << soc.received << ",\"runtime_pv_writes\":" << soc.pv_runtime_writes
      << ",\"wire_bytes\":" << soc.network_stats().link_bytes
      << ",\"network_injected_payload_bytes\":" << soc.network_stats().read_bytes
      << ",\"network_delivered_payload_bytes\":" << soc.network_stats().write_bytes
      << ",\"drained\":true}\n";
    require(numeric,"SSM numerical output differs from oracle");
    require(soc.sent==soc.received && soc.sent>0,"transaction conservation");
    for (const auto &map:address_maps)
      require(!map || map->drained(),"local address map retained an unfinished transaction");
    require(soc.pv_runtime_writes==0,"runtime PV write bypassed timed visibility");
    std::ofstream schedule_report(output+".scheduler.json");
    schedule_report << "{\"mode\":\"" << scheduler << "\",\"soc_xfer_calls\":"
      << soc.xfer_calls << ",\"model_ticks\":" << soc.now
      << ",\"host_simulation_seconds\":" << host_simulation_seconds;
    schedule_report << ",\"skipped_core_cycles\":[";
    for (unsigned id = 0; id < count; ++id) {
      if (id) schedule_report << ',';
      schedule_report << skipped[id];
    }
    schedule_report << "]}\n";
    if (profile_host) {
      std::ofstream profile(output+".host_profile.json");
      require(profile.good(),"cannot open host timing report");
      profile << "{\"schema_version\":\"wse-host-by-operation-1\","
        << "\"clock\":\"steady_clock wall nanoseconds\","
        << "\"boundary\":\"core Work/Xfer callbacks grouped by active timed operation; op 0 is boot, between-operation wait and finisher; SoC separate\","
        << "\"soc_xfer_ns\":" << soc_host_ns << ",\"rows\":[";
      bool first=true;
      for (unsigned core=0;core<count;++core) for (const auto& item : host_meters[core]) {
        if (!first) profile << ',';
        first=false;
        const auto& meter=item.second;
        profile << "{\"core\":" << core << ",\"op_index\":" << item.first
          << ",\"work_ns\":" << meter.work_ns << ",\"xfer_ns\":" << meter.xfer_ns
          << ",\"work_calls\":" << meter.work_calls << ",\"xfer_calls\":" << meter.xfer_calls << '}';
      }
      profile << "]}\n";
    }
    std::ofstream storage(output+".storage.json");
    require(storage.good(),"cannot open functional storage report");
    storage << "{\"schema_version\":\"wse-functional-storage-1\","
      << "\"host_materialized_page_bytes\":" << soc.materialized_bytes()
      << ",\"page_bytes\":4096,\"device_capacity_source\":"
      << (std::ifstream(bundle+"/regions.tsv")?"\"bundle/regions.tsv\"":"null") << "}\n";
    std::cout << "PASS " << count << " core kernel; real retirement, timed service and drain\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "FAIL: " << e.what() << '\n';
    return 1;
  }
}
