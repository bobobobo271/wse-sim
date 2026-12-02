// Actual SSM VecPipe, compiled against either the archived or updated header.
// Component-only scheduling benchmark: no claim of whole-core speedup.
#include WSE_WAIT_PIPE_HEADER
#include <chrono>
#include <iostream>
#include <stdexcept>
using namespace superScalar;
static void check(bool value) { if(!value) throw std::runtime_error("VecPipe event equivalence"); }
static void mix(uint64_t& hash,uint64_t value) { hash=(hash^value)*1099511628211ull; }
int main(int argc,char** argv) {
  const unsigned batches=argc>1?std::stoul(argv[1]):100000;
  const bool jump=argc>2 && std::string(argv[2])=="jump";
  std::vector<VecUopPtr> uops;
  for(unsigned i=0;i<16;++i) {
    auto cmd=std::make_shared<BlockCommand>(); cmd->bid=ROBID(i,false); cmd->stid=i%2;
    auto u=std::make_shared<VecUop>(i,cmd,TileOp::TADD);
    u->latency=3+(i*17)%98; // Includes out-of-order finishes and long wait gaps.
    uops.push_back(u);
  }
  uint64_t checksum=1469598103934665603ull,calls=0,elapsed=0,popped=0;
  const auto begin=std::chrono::steady_clock::now();
  for(unsigned batch=0;batch<batches;++batch) {
    VecPipe pipe; pipe.SetDepth(16);
    for(auto& u:uops) pipe.Push(u,0);
    check(!pipe.CanAccept());
    // Flush a subset; surviving deadline/cache must match the original model.
    if(batch%3==0) pipe.Flush(ROBID(10,false),1);
    uint64_t tick=0;
    while(pipe.Size()) {
      while(pipe.HasCompleted()) {
        auto u=pipe.PopCompleted(); check(bool(u));
        check(tick==u->latency-1);
        mix(checksum,u->cellIdx); mix(checksum,tick);
        check(u->cycleInfo->completeCycle==u->latency);
        ++popped;
      }
      if(!pipe.Size()) break;
      uint64_t step=1;
#ifdef WSE_EVENT_PIPE
      if(jump) step=pipe.NextAdvance();
      check(step>0 && step<UINT64_MAX);
      pipe.Advance(step);
#else
      check(!jump); pipe.Advance();
#endif
      tick+=step; ++calls;
    }
    elapsed+=tick;
  }
  // A completed result still owns its finite slot until drained.
  VecPipe held; held.SetDepth(1); held.Push(uops[0],7);
  for(unsigned i=0;i<10;++i) held.Advance();
  check(held.HasCompleted() && !held.CanAccept());
  check(held.PopCompleted()==uops[0] && held.CanAccept());
  // Preserve latency-one, re-Push, and a new arrival inside a wait interval.
  uops[0]->latency=1; held.Push(uops[0],100);
  check(held.HasCompleted()); check(held.PopCompleted()==uops[0]);
  check(uops[0]->cycleInfo->completeCycle==101);
  uops[0]->latency=4; held.Push(uops[0],101);
  held.Advance(); held.Advance(); check(!held.HasCompleted());
  held.Advance(); check(held.PopCompleted()==uops[0]);
  VecPipe arrivals; arrivals.SetDepth(2);
  uops[0]->latency=10; uops[1]->latency=2;
  arrivals.Push(uops[0],0); arrivals.Advance(); arrivals.Advance();
  arrivals.Push(uops[1],2); arrivals.Advance();
  check(arrivals.PopCompleted()==uops[1] && !arrivals.HasCompleted());
  for(unsigned i=0;i<6;++i) arrivals.Advance();
  check(arrivals.PopCompleted()==uops[0]);
  std::cout << "{\"checksum\":" << checksum << ",\"pop_count\":" << popped
    << ",\"model_advances\":" << elapsed << ",\"advance_calls\":" << calls
    << ",\"host_seconds\":" << std::chrono::duration<double>(std::chrono::steady_clock::now()-begin).count() << "}\n";
}
