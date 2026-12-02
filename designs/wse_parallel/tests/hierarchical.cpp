#include "wse_parallel/model.hpp"
#include <iostream>
#include <map>
#include <stdexcept>
#include <tuple>
using namespace wse_parallel;
void require(bool ok,const char *why) { if (!ok) throw std::runtime_error(why); }
Result run(unsigned workers,bool reference,unsigned depth,bool calendar) {
  auto config=hierarchical_config(8,4,depth);
  if (!calendar) config.calendar.clear();
  System system(config,workers,reference);
  std::uint64_t wire=0;
  for (unsigned card=0;card<8;++card) {
    // Distinct source dies, concurrent incast to the same expert-card gateway.
    const unsigned src=card*160+120+card;
    const unsigned dst=160+40+12;
    const auto edges=tree_route(config,src,dst);
    Flow f{card+1,src,156,{dst},edges}; f.release=17;
    f.traffic_class=card%2;
    require(system.submit(f),"hierarchical runtime injection");
    wire+=edges.size()*3*64;
  }
  system.drain();
  const auto &r=system.result();
  require(r.read_bytes==8*156 && r.write_bytes==8*156,"payload conservation");
  require(r.link_bytes==wire,"per-hop wire conservation");
  require(r.max_input_occupancy<=depth,"finite receive buffers");
  std::map<std::tuple<unsigned,unsigned,std::uint64_t>,unsigned> service;
  std::map<unsigned,unsigned> completes,retires;
  for (const auto &e:r.events) {
    require(e.time>=17,"release constraint");
    if (e.kind==5) ++completes[e.id];
    if (e.kind==6) retires[e.id]=1;
    if (e.kind==3) {
      unsigned rate=e.direction>=6?7:1;
      require(++service[{e.node,e.direction,e.time}]<=rate,"physical line rate");
      if (calendar) require(config.calendar[e.time%16]==(e.id-1)%2,"Calendar admission");
    }
  }
  for (unsigned id=1;id<=8;++id) require(completes[id]==1 && retires[id]==1,"exactly one destination completion and retirement");
  return r;
}
void same(const Result &a,const Result &b) {
  require(a.model_time==b.model_time && a.events.size()==b.events.size(),"canonical size/time");
  for (size_t i=0;i<a.events.size();++i) {
    const auto &x=a.events[i],&y=b.events[i];
    require(std::tie(x.kind,x.time,x.seq,x.id,x.source,x.node,x.flit,x.direction,x.bytes)==
            std::tie(y.kind,y.time,y.seq,y.id,y.source,y.node,y.flit,y.direction,y.bytes),"canonical events");
  }
}
int main() {
  try {
    const auto ref=run(0,true,2,true);
    for (unsigned workers:{0u,1u,2u,4u}) same(ref,run(workers,false,2,true));
    const auto deep=run(0,false,16,true),open=run(0,false,16,false);
    require(ref.credit_stalls>0,"finite credit pressure exercised");
    require(ref.model_time>deep.model_time,"deeper buffering changes measured latency");
    require(deep.calendar_stalls>0 && open.calendar_stalls==0,"Calendar contention exercised");
    std::cout<<"PASS 8 cards x 4 dies x 40 routers; depth2="<<ref.model_time
      <<" depth16="<<deep.model_time<<" open="<<open.model_time
      <<" NoC ticks; wire="<<ref.link_bytes<<"; credit stalls="<<ref.credit_stalls
      <<"; reference=batch=workers1/2/4\n";
  } catch(const std::exception &e) { std::cerr<<e.what()<<'\n'; return 1; }
}
