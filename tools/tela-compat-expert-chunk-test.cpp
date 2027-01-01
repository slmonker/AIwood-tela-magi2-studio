// CPU test. Use patched native/src as include root. original_policy.h
// optionally supplies the old header renamed to tela::models::magi2_old.
#include "models/magi2/memory_policy.h"
#include <cstdio>
#include <cassert>
#if __has_include("original_policy.h")
#include "original_policy.h"
#define HAS_LEGACY 1
#endif
using namespace tela::models::magi2;
static_assert(studio_expert_rows("1024")==1024 && studio_expert_rows("2048")==2048);
static_assert(studio_expert_rows("4096")==4096 && studio_expert_rows("8192")==8192);
static_assert(!studio_expert_rows("") && !studio_expert_rows("0") && !studio_expert_rows("512"));
static_assert(!studio_expert_rows(" 8192") && !studio_expert_rows("8192x") && !studio_expert_rows("4096 "));
static_assert(!studio_expert_rows("16384") && !studio_expert_rows("4e3") && !studio_expert_rows("40960"));
int main() {
  constexpr auto mib=CacheGuard::mib, gib=mib*1024;
  const std::vector<std::size_t> pieces(33,512*mib);
  const auto measure=[](const auto& layout){
    return (std::size_t(layout.chunks.expert_rows)*96+std::size_t(layout.chunks.token_rows)*64)*1024;
  };
  std::size_t n=0;
  for (std::size_t vram=0;vram<=40*gib;vram+=256*mib) {
    for (int limit : {0,256,512,1024,2048,4096}) for (int cap_gib : {0,2,7,15,32}) {
      const auto cap=gib*cap_gib;
      const auto attempt=[&](int ex) { return auto_cache_plan(vram,pieces,2,measure,cap,limit,ex); };
      const auto a=try_expert_rows(0,114608,limit,0,false,attempt);
#ifdef HAS_LEGACY
      const auto b=tela::models::magi2_old::auto_cache_plan(vram,pieces,2,measure,cap,limit);
      assert(a.weights==b.weights && a.workspace==b.workspace && a.fits==b.fits && a.ring==b.ring);
      assert(a.chunks.token_rows==b.chunks.token_rows && a.chunks.expert_rows==b.chunks.expert_rows);
#endif
      for (int user : {1024,2048,4096,8192}) {
        const auto picked=try_expert_rows(user,114608,limit,0,false,attempt);
        if (picked.fits) {
          assert(picked.workspace+picked.weights<=vram && picked.weights<=cap);
          assert(picked.chunks.token_rows>0 && (!limit || picked.chunks.token_rows<=limit));
          assert(picked.chunks.expert_rows>0 && picked.chunks.expert_rows<=user);
          if (limit==256 || limit==512) assert(picked.chunks.expert_rows<=limit);
          if (vram>=32*gib && limit!=512 && limit!=256) {
            assert(picked.chunks.expert_rows==user);
            assert(picked.chunks.token_rows==a.chunks.token_rows);
          }
        } else assert(picked.chunks.expert_rows<=256);
        ++n;
      }
    }
  }
  for (int user : {1024,2048,4096,8192}) {
    for (int rows : {1,31,255,256,257,513,1025,2049,4097,8000,8192,114608}) {
      int tries=0;
      auto p=try_expert_rows(user,rows,1024,0,false,[&](int ex) {
        if (!tries) assert(ex==std::min(user,rows));
        ++tries;
        return AutoCachePlan{0,0,{1024,ex,0},ex<=1024};
      });
      assert(tries>=1 && tries<=4 && p.fits && p.chunks.expert_rows==std::min(rows,1024));
      auto minimal=[](int ex) {return AutoCachePlan{0,0,{1024,ex,0},true};};
      assert(try_expert_rows(user,rows,0,0,true,minimal).chunks.expert_rows==std::min(rows,256));
      assert(try_expert_rows(user,rows,0,1,false,minimal).chunks.expert_rows==std::min(rows,512));
      assert(try_expert_rows(user,rows,0,2,false,minimal).chunks.expert_rows==std::min(rows,256));
    }
  }
  std::printf("PASS %zu manual and %zu auto plans, strict parsing, reduced row counts, retries, short inputs, budgets, fallback.\n",n,n/4);
}
