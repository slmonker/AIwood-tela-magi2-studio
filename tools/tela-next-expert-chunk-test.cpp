// CPU-only policy checks. MSVC /std:c++20 /I native\src
#include "models/magi2/studio_vram.h"
#include "models/magi2/config.h"
#include <cassert>
#include <cstdio>
using namespace tela::models::magi2;
using namespace tela::models::magi2::studio_vram;
static_assert(moe_scratch_bytes_per_token(Config::magi2_482b(),false)==59504);
static_assert(moe_scratch_bytes_per_token(Config::magi2_482b(),true)==92272);
static_assert(expert_request("")==0 && expert_request("02048")==0 && expert_request("2048.0")==0);
static_assert(expert_request("1024")==1024 && expert_request("2048")==2048 &&
              expert_request("4096")==4096 && expert_request("8192")==8192);
static_assert(expert_request("1024 ")==0 && expert_request("16384")==0 && expert_request("256")==0);
static_assert(chunks(30992*mib,114608,4096,4096,0).experts==1024);
static_assert(chunks(30992*mib,114608,4096,4096,0,8192).experts==8192);
static_assert(chunks(30992*mib,114608,4096,4096,0,8192).tokens==1024);
static_assert(chunks(30992*mib,114608,4096,4096,0,8192,false).tokens==4096);
static_assert(smaller_expert_request(8192,2000)==1024 && smaller_expert_request(4096,32768)==2048);
int main(){
 int checked=0;
 for(int f:{512,4096,8192,8193,16383,16384,16385,30992,48000})
 for(int rows:{32,255,256,768,1024,1025,1984,2048,4096,4567,8192,24575,24576,65535,65536,114608,234567})
 for(int tokens:{32,1024,2048,3072,8192})
 for(int exp:{256,1024,2048,4096,8192,32768})
 for(int level:{0,1,2,3}) {
   auto limit=level>=2?256:level?512:(f<=8192||rows>=65536)?1024:(f<=16384||rows>=24576)?2048:4096;
   auto a=chunks(f*mib,rows,tokens,exp,level);
   assert(a.experts==std::min(exp,limit) && a.tokens==std::min(tokens,limit));
   for(int request:{1024,2048,4096,8192}) for(bool av:{true,false}) {
     auto b=chunks(f*mib,rows,tokens,exp,level,request,av);
     assert(b.tokens==(!av&&!level?tokens:a.tokens));
     assert(b.experts==(level?a.experts:std::min(rows,request)));
     int n=request;
     while(n) {
       int next=smaller_expert_request(n,rows);
       assert(next>=0 && next<std::min(n,rows));
       n=next;
     }
     ++checked;
   }
 }
 printf("PASS %d manual planning cases, default behavior and scratch estimates\n",checked);
}
