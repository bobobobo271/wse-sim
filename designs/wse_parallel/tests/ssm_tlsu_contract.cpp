// Native TLSU boundary tests. No substitute timing or functional backend.
#include "frontend/tlsu/TlsuFrontend.h"
#include "group/tlsu/L2/l2_inst_buffer.h"
#include "infra/SimSys.h"
#include "ModelCommon/bus/TlsuL2Bus.h"
#include <iostream>
#include <stdexcept>
#include <vector>
using namespace superScalar;
static void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
struct Fixture {
    SimSys sim;
    TlsuFrontend frontend;
    SimQueue<TlsuL2InstReq> requests;
    SimQueue<TlsuL2Resp> responses;
    Fixture() {
        frontend.sim=&sim;
        frontend.m_l2InstReqQ=&requests;
        frontend.m_l2RespQ=&responses;
        frontend.Build();
    }
    void tick() {
        ++sim.cycles;
        responses.Work(); frontend.Work(); frontend.Xfer(); requests.Work();
    }
    void store(unsigned bid, uint64_t address) {
        MemReqBus r{};
        r.vld=true; r.stid=0; r.peID=0;
        r.bid=r.rid=r.lsID=ROBID(bid,false);
        r.instUid=bid; r.addr=address; r.size=4;
        r.is_load=false; r.tile.op=TileOp::TSTORE;
        r.tile.baseAddrTR=0x1000; r.tile.baseAddrDstTR=0x2000;
        require(frontend.PipeEntry(r,LsKind::TILE_ST),"tile not admitted");
        frontend.NotifyTileRenameDone(r.bid,0);
    }
};
static void order(bool overlap) {
    Fixture f;
    f.store(4,0x800000); f.store(5,overlap?0x800002:0x800004);
    for(int i=0;i<8;++i) f.tick();
    require(f.requests.Size()==(overlap?1U:2U),"byte overlap gate changed");
    require(f.frontend.stats.scbWawTile==0,"actual tile write order violation");
    if(!overlap) {
        require(f.frontend.stats.scbWawTileAlias==1,"cacheline alias not classified");
        return;
    }
    const auto older=f.requests.Read();
    TlsuL2Resp ack{};
    ack.instId=older.instId; ack.stid=older.stid; ack.bid=older.bid;
    ack.isLoad=false; ack.complete=true;
    f.responses.Write(ack);
    for(int i=0;i<8;++i) f.tick();
    require(f.requests.Size()==1 && f.requests.Read().instId==5,
            "overlapping younger write did not await the older response");
}
static void shared_scalar(bool write) {
    SL2Config config;
    GFSIM::SL2::InstBuffer ib(config,nullptr,nullptr);
    SimQueue<TlsuL2InstReq> requests;
    SimQueue<TlsuL2Resp> responses;
    SimQueue<GFUMemReq> memory_requests, memory_responses;
    ib.m_instReqQ=&requests; ib.m_respQ=&responses;
    ib.m_memReqQ=&memory_requests; ib.m_memRspQ=&memory_responses;
    TlsuL2InstReq req{};
    req.instId=91; req.stid=0; req.bid=ROBID(9,false);
    req.op=write?TlsuL2Op::SHARED_SCALAR_STORE:TlsuL2Op::SHARED_SCALAR_LOAD;
    req.baseAddrGm=0x100007; req.accessSize=1; req.scalarData=0xa5;
    requests.Write(req); requests.Work(); ib.Work(); memory_requests.Work();
    require(memory_requests.Size()==1,"shared scalar request missing");
    auto mem=memory_requests.Read();
    require(mem.lsuTypeId==LSUType::BRIDGE_TABLE,"scalar WRSP routing tag missing");
    require(mem.size==1 && mem.addr==req.baseAddrGm && mem.is_store==write,
            "scalar request extent changed");
    if(write) require(mem.data8b[0]==0xa5,"partial write lost data");
    require(responses.Empty(),"scalar completion before memory response");
    mem.data8b[0]=0xa5;
    memory_responses.Write(mem); memory_responses.Work(); ib.Work(); responses.Work();
    require(responses.Size()==1,"scalar completion missing");
    auto result=responses.Read();
    require(result.instId==91 && result.bid==req.bid && result.isLoad==!write &&
            result.complete && result.size==1,"scalar response identity/extent");
    if(!write) require(result.hasData && result.data.size()==1 && result.data[0]==0xa5,
                       "load returned incorrect bytes");
    ib.Work(); responses.Work(); require(responses.Empty(),"duplicate scalar completion");
}
int main() {
    try { order(false); order(true); shared_scalar(false); shared_scalar(true); }
    catch(const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
    std::cout<<"PASS native TLSU: disjoint bytes overlap, conflicting bytes await response; scalar data and WRSP identity\n";
}
