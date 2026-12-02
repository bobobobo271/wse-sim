// Stream-check the native TrackEvent fields emitted by comparison/native_trace.py.
// Field numbers are from Perfetto v59.1 / perfetto Python package 0.59.1.
// This checks the complete original protobuf, not a summary or filtered trace.
#include <zlib.h>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>
using U=uint64_t; using S=std::string_view;
void check(bool ok,const char*why){if(!ok)throw std::runtime_error(why);}
struct Reader{
 S s;size_t p=0; explicit Reader(S v):s(v){}
 U var(){U v=0;for(unsigned i=0;i<10;i++){check(p<s.size(),"truncated varint");unsigned b=(unsigned char)s[p++];check(i<9||b<2,"varint overflow");v|=U(b&127)<<(i*7);if(!(b&128))return v;}throw std::runtime_error("bad varint");}
 S take(U n){check(n<=s.size()-p,"truncated field");S v=s.substr(p,n);p+=n;return v;}
 bool next(unsigned &id,unsigned &wire,U &v,S &b){if(p==s.size())return false;U t=var();id=t>>3;wire=t&7;v=0;b={};check(id>0,"field zero");if(wire==0)v=var();else if(wire==1){auto q=take(8);std::memcpy(&v,q.data(),8);}else if(wire==2)b=take(var());else if(wire==5)take(4);else throw std::runtime_error("unsupported protobuf wire type");return true;}
};
struct Track{U parent=0,start=0,last=0;bool active=false;std::string name;};
std::unordered_map<U,Track> tracks;
std::unordered_map<U,std::string> names,annotations;
std::unordered_set<U> pending;
U packets=0,events=0,intervals=0,instants=0,flows=0,flow_ends=0,counters=0,first=0,iteration_ns=0,iteration_track=0;
bool first_seen=false;
void intern(S bytes){Reader r(bytes);unsigned id,w;U v;S b;while(r.next(id,w,v,b))if(id==2||id==3){Reader entry(b);unsigned k,ew;U val,i=0;S text,str;while(entry.next(k,ew,val,str)){if(k==1)i=val;if(k==2)text=str;}check(i>0,"invalid intern id");auto &dict=id==2?names:annotations;auto it=dict.find(i);check(it==dict.end()||it->second==text,"intern id changed");dict[i]=std::string(text);}}
void descriptor(S bytes){Reader r(bytes);unsigned id,w;U v,u=0,parent=0;S b,n;while(r.next(id,w,v,b)){if(id==1)u=v;if(id==5)parent=v;if(id==2)n=b;}check(u>0,"track uuid missing");check(!parent||tracks.count(parent),"parent track missing");check(!tracks.count(u),"duplicate track descriptor");tracks[u]=Track{parent,0,0,false,std::string(n)};}
void event(S bytes,U ts){Reader r(bytes);unsigned id,w;U v,type=0,track=0,ni=0,eid=0;bool has_id=false;S b;std::vector<U> out,in;
 while(r.next(id,w,v,b)){
  if(id==9)type=v;if(id==11)track=v;if(id==10)ni=v;
  if(id==47)out.push_back(v);if(id==48)in.push_back(v);
  if(id==4){Reader a(b);unsigned k,aw;U x,n=0,value=0;S z;while(a.next(k,aw,x,z)){if(k==1)n=x;if(k==4)value=x;}if(annotations[n]=="event_id"){eid=value;has_id=true;}}
 }
 check(tracks.count(track),"event track missing");check(type>=1&&type<=4,"unknown TrackEvent type");auto &t=tracks.at(track);
 for(U f:out){check(pending.insert(f).second,"duplicate live flow");flows++;}
 for(U f:in){check(pending.erase(f)==1,"flow has no producer");flow_ends++;}
 if(type==1||type==3){check(names.count(ni),"event name not interned");auto &name=names.at(ni);if(name!="producer.complete"&&name!="Speculative decode iteration"){
   check(has_id,"event id absent");if(!first_seen){first=eid;first_seen=true;}check(eid==first+events,"missing/reordered workload event id");events++;
  }
  if(name=="Speculative decode iteration")iteration_track=track;
 }
 if(type==1){check(!t.active,"nested service interval");check(ts>=t.last,"serial interval overlap");t.start=ts;t.active=true;}
 if(type==2){check(t.active,"end without begin");check(ts>=t.start,"negative duration");t.active=false;t.last=ts;intervals++;if(track==iteration_track)iteration_ns=ts-t.start;}
 if(type==3)instants++;if(type==4)counters++;
}
void trace(S);
void packet(S bytes){packets++;Reader r(bytes);unsigned id,w;U v,ts=0;S b,ev,desc,data,compressed;
 while(r.next(id,w,v,b)){if(id==8)ts=v;if(id==11)ev=b;if(id==60)desc=b;if(id==12)data=b;if(id==50)compressed=b;}
 if(!compressed.empty()){
  std::vector<unsigned char> buf(2*1024*1024);uLongf length;int rc;
  do{length=buf.size();rc=uncompress(buf.data(),&length,(const Bytef*)compressed.data(),compressed.size());if(rc==Z_BUF_ERROR){check(buf.size()<128*1024*1024,"oversize compressed packet");buf.resize(buf.size()*2);}}while(rc==Z_BUF_ERROR);
  check(rc==Z_OK,"invalid compressed packet");trace(S((char*)buf.data(),length));
 }
 if(!data.empty())intern(data);if(!desc.empty())descriptor(desc);if(!ev.empty())event(ev,ts);
}
void trace(S bytes){Reader r(bytes);unsigned id,w;U v;S b;while(r.next(id,w,v,b)){check(id==1&&w==2,"unexpected Trace field");packet(b);}}
U file_var(std::istream &f){U v=0;for(unsigned i=0;i<10;i++){int b=f.get();check(b!=EOF,"truncated stream varint");check(i<9||b<2,"stream varint overflow");v|=U(b&127)<<(i*7);if(!(b&128))return v;}throw std::runtime_error("invalid stream varint");}
bool begins(const std::string&s,const char*p){return s.rfind(p,0)==0;}
int main(int argc,char**argv){try{
 check(argc==2,"usage: native_stream_verify FILE.pftrace");std::ifstream f(argv[1],std::ios::binary);check(bool(f),"cannot open trace");
 while(f.peek()!=EOF){check(file_var(f)==10,"unexpected top-level Trace tag");U n=file_var(f);check(n<256*1024*1024,"oversize packet");std::string data(n,'\0');f.read(data.data(),n);check(U(f.gcount())==n,"truncated top-level packet");packet(data);}
 check(pending.empty(),"unconsumed flows");U cards=0,dies=0,cores=0,cube=0,vec=0;
 for(auto &kv:tracks){auto&t=kv.second;check(!t.active,"unterminated interval");std::string parent=t.parent?tracks.at(t.parent).name:"";
  if(parent=="Cards")cards++;
  if(begins(t.name,"Die ")){check(begins(parent,"Card "),"bad die parent");dies++;}
  if(begins(t.name,"Core ")){check(begins(parent,"Die "),"bad core parent");cores++;}
  if(t.name=="Cube"||t.name=="Vec"||t.name=="MEM"||t.name=="SRAM")check(begins(parent,"Core "),"bad unit parent");
  if(t.name=="Cube")cube++;if(t.name=="Vec")vec++;
 }
 std::cout<<"{\"passed\":true,\"validator\":\"streaming original native protobuf\",\"events\":"<<events<<",\"packets\":"<<packets<<",\"intervals\":"<<intervals<<",\"instants\":"<<instants<<",\"flows\":"<<flows<<",\"flow_ends\":"<<flow_ends<<",\"counters\":"<<counters<<",\"cards\":"<<cards<<",\"dies\":"<<dies<<",\"cores\":"<<cores<<",\"cube_tracks\":"<<cube<<",\"vec_tracks\":"<<vec<<",\"tracks\":"<<tracks.size()<<",\"iteration_duration_ns\":"<<iteration_ns<<",\"zlib\":\""<<zlibVersion()<<"\"}\n";
 }catch(const std::exception&e){std::cerr<<e.what()<<"\n";return 1;}}
