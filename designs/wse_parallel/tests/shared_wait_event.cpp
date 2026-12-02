// Actual SSM SharedPipe: finite completion retention and original handoff rules.
#include WSE_WAIT_PIPE_HEADER
#include <chrono>
#include <iostream>
#include <stdexcept>
using namespace superScalar;
static void check(bool value) { if(!value) throw std::runtime_error("SharedPipe event equivalence"); }
static void mix(uint64_t& hash,uint64_t value) { hash=(hash^value)*1099511628211ull; }
int main(int argc,char** argv) {
  const unsigned batches=argc>1?std::stoul(argv[1]):1000000;
  const bool jump=argc>2 && std::string(argv[2])=="jump";
  std::vector<VecSharedReq> reqs;
  for(unsigned i=0;i<8;++i) {
    auto cmd=std::make_shared<BlockCommand>(); cmd->bid=ROBID(i,false); cmd->stid=i%4;
    VecSharedReq r; r.uop=std::make_shared<VecUop>(i,cmd,TileOp::TCVT);
    r.uop->latency=4+(i*17)%98;
    r.uop->sharedLatencyIncludesHandoffs=(i%2==0);
    r.peId=i%4; r.op=SharedOp::CVT; reqs.push_back(r);
  }
  uint64_t checksum=1469598103934665603ull,calls=0,elapsed=0,popped=0;
  const auto begin=std::chrono::steady_clock::now();
  for(unsigned batch=0;batch<batches;++batch) {
    SharedPipe pipe; pipe.SetDepth(8); pipe.SetLatency(11);
    for(auto& r:reqs) pipe.Push(r,0);
    check(!pipe.CanAccept());
    uint64_t tick=0;
    while(pipe.Size()) {
      while(pipe.HasCompleted()) {
        auto r=pipe.PeekCompleted(); check(bool(r.uop));
        check(pipe.PeekCompleted().uop==r.uop); // Peek retains the slot.
        const uint64_t latency=r.uop->sharedLatencyIncludesHandoffs?r.uop->latency-3:11;
        check(tick==latency);
        mix(checksum,r.uop->cellIdx); mix(checksum,r.peId); mix(checksum,tick);
        if(batch%2) check(pipe.PopCompleted().uop==r.uop); else pipe.DropCompleted();
        ++popped;
      }
      if(!pipe.Size()) break;
      uint64_t step=1;
#ifdef WSE_EVENT_PIPE
      if(jump) step=pipe.NextAdvance();
      check(step>0 && step<UINT64_MAX); pipe.Advance(step);
#else
      check(!jump); pipe.Advance();
#endif
      tick+=step; ++calls;
    }
    elapsed+=tick;
  }
  SharedPipe held; held.SetDepth(1); held.Push(reqs[0],7);
  for(unsigned i=0;i<10;++i) held.Advance();
  check(held.HasCompleted() && !held.CanAccept());
  check(held.PeekCompleted().uop==reqs[0].uop && held.Size()==1);
  held.DropCompleted(); check(held.CanAccept() && !held.HasCompleted());
  held=SharedPipe(); held.SetLatency(0);
  auto legacy=reqs[1]; legacy.uop->latency=0;
  held.Push(legacy,100); check(!held.HasCompleted()); held.Advance();
  check(held.PopCompleted().uop==legacy.uop);
  // An arrival in the gap must not acquire the earlier request's deadline.
  SharedPipe arrivals; arrivals.SetLatency(4);
  arrivals.Push(legacy,0); arrivals.Advance(); arrivals.Advance();
  arrivals.Push(legacy,2); arrivals.Advance(); arrivals.Advance();
  check(arrivals.PopCompleted().uop==legacy.uop && !arrivals.HasCompleted());
  arrivals.Advance(); arrivals.Advance(); check(arrivals.HasCompleted());
  std::cout << "{\"checksum\":" << checksum << ",\"pop_count\":" << popped
    << ",\"model_advances\":" << elapsed << ",\"advance_calls\":" << calls
    << ",\"host_seconds\":" << std::chrono::duration<double>(std::chrono::steady_clock::now()-begin).count() << "}\n";
}
