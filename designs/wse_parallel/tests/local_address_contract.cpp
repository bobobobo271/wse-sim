// Small facade contract: no native core execution or performance measurement.
#include "../cosim/local_address_soc.hpp"
#include <array>
#include <cassert>
#include <deque>
#include <iostream>
using wse_decode::LocalAddressSoc;
struct Parent final : soc_intf {
  struct Tx { soc_send_msg_t m; std::vector<unsigned char> data; };
  std::map<uint64_t,unsigned char> memory;
  std::deque<Tx> requests, replies;
  bool pv_read(void* p,uint64_t a,uint32_t n) override { for(unsigned i=0;i<n;++i) static_cast<unsigned char*>(p)[i]=memory[a+i]; return true; }
  bool pv_write(const void* p,uint64_t a,uint32_t n) override { for(unsigned i=0;i<n;++i) memory[a+i]=static_cast<const unsigned char*>(p)[i]; return true; }
  uint64_t get_base_addr(uint32_t) override { return 0; }
  uint32_t get_port_id(uint64_t a) override { return (a>>8)&1; }
  bool can_send_req(const soc_send_msg_t&) override { return true; }
  uint32_t send_channel(const soc_send_msg_t& m) override {
    Tx t{m,{}}; if(!m.is_read) t.data.assign(static_cast<unsigned char*>(m.data),static_cast<unsigned char*>(m.data)+m.size);
    t.m.data=nullptr; requests.push_back(std::move(t)); return 0; // send has no numeric success convention
  }
  uint32_t send_br_channel(const soc_send_msg_t&) override { return 0; }
  void complete() {
    Tx t=std::move(requests.front()); requests.pop_front();
    if(t.m.is_read) {t.data.resize(t.m.size);pv_read(t.data.data(),t.m.addr,t.m.size);}
    else for(unsigned i=0;i<t.m.size;++i) if((t.m.byte_mask[i/64]>>(i%64))&1) memory[t.m.addr+i]=t.data[i];
    replies.push_back(std::move(t));
  }
  bool has_pop_req(const soc_recv_msg_t& m) override { for(auto& t:replies) if(t.m.src_id==m.src_id && (t.m.port_id^1)==m.port_id) return true; return false; }
  uint32_t recv_channel(soc_recv_msg_t* m) override {
    for(auto it=replies.begin();it!=replies.end();++it) if(it->m.src_id==m->src_id && (it->m.port_id^1)==m->port_id) {
      auto& t=*it; assert(m->size>=t.m.size); if(t.m.is_read) std::memcpy(m->data,t.data.data(),t.m.size);
      m->addr=t.m.addr;m->size=t.m.size;m->txn_id=t.m.txn_id;m->src_id=t.m.src_id;m->is_read=t.m.is_read;m->type=t.m.is_read?SOC_BUS_OP::RDAT:SOC_BUS_OP::WRSP;
      auto id=m->txn_id;replies.erase(it);return id;
    }
    return 0;
  }
};
template<class F> void rejects(F f) {bool caught=false;try {f();}catch(const std::runtime_error&){caught=true;}assert(caught);}
int main() {
 Parent p;
 auto aliases=[](uint64_t base){return std::vector<LocalAddressSoc::Alias>{{0x2000,256,base,"private"},{LocalAddressSoc::WaitAddress,8,LocalAddressSoc::WaitAddress,"control"}};};
 LocalAddressSoc a(p,0,0,aliases(0x4000)),b(p,1,1000,aliases(0x5100));
 std::array<unsigned char,4> initial{10,20,30,40},payload{1,2,3,4},out{};
 a.pv_write(initial.data(),0x2000,4);b.pv_write(initial.data(),0x2000,4);
 auto send=[&](LocalAddressSoc& s,unsigned src,bool read,unsigned txn){soc_send_msg_t m;m.type=read?SOC_BUS_OP::RREQ:SOC_BUS_OP::WDAT;m.is_read=read;m.src_id=src;m.txn_id=txn;m.addr=0x2000;m.size=4;m.data=payload.data();m.port_id=s.get_port_id(m.addr);m.byte_mask[0]=5;assert(s.can_send_req(m));s.send_channel(m);return m.port_id;};
 auto pa=send(a,0,false,7),pb=send(b,1,false,7);
 a.pv_read(out.data(),0x2000,4);assert(out==initial);assert(!a.drained()&&!b.drained());
 p.complete();p.complete();
 auto receive=[&](LocalAddressSoc& s,unsigned src,unsigned port,unsigned txn){soc_recv_msg_t r;r.src_id=src;r.port_id=port^1;r.size=4;r.data=out.data();assert(s.has_pop_req(r));assert(s.recv_channel(&r)==txn);assert(r.addr==0x2000&&r.src_id==src&&r.port_id==(port^1));};
 receive(b,1,pb,7);receive(a,0,pa,7);
 a.pv_read(out.data(),0x2000,4);assert((out==std::array<unsigned char,4>{1,20,3,40}));
 initial={90,91,92,93};b.pv_write(initial.data(),0x2000,4);
 pa=send(a,0,true,8);pb=send(b,1,true,8);p.complete();p.complete();
 receive(a,0,pa,8);assert((out==std::array<unsigned char,4>{1,20,3,40}));receive(b,1,pb,8);assert(out==initial);
 uint32_t op=1;soc_send_msg_t m;m.type=SOC_BUS_OP::WDAT;m.addr=LocalAddressSoc::WaitAddress;m.size=4;m.data=&op;m.src_id=1;m.txn_id=9;
 b.send_channel(m);uint32_t mapped=0;std::memcpy(&mapped,p.requests.back().data.data(),4);assert(mapped==1001&&op==1);p.complete();soc_recv_msg_t r;r.src_id=1;r.port_id=1;r.size=4;r.data=out.data();assert(b.has_pop_req(r));assert(b.recv_channel(&r)==9);assert(r.addr==m.addr);
 rejects([&]{a.physical(0x20ff,2);});m.src_id=0;rejects([&]{b.can_send_req(m);});
 assert(a.drained()&&b.drained());std::cout<<"PASS private PV/timed isolation; same txn across sources; reverse-port replies; delayed masked visibility; control ID mapping; drain\n";
}
