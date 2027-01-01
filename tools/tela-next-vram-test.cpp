// Apply tela-next-vram.patch to the matching Studio sources, then build
// with a C++20 compiler and native/src on the include path. No GPU needed.
#include "models/magi2/studio_vram.h"
#include <cstdio>

using namespace tela::models::magi2::studio_vram;
constexpr CacheGuard desktop{3072 * mib, 1280 * mib};
static_assert(desktop.trigger() == 2944 * mib);
static_assert(desktop.confirm(2937 * mib));
static_assert(!desktop.confirm(2944 * mib));
static_assert(!desktop.confirm(1200 * mib));
static_assert(desktop.rebalance(2937 * mib, 12772 * mib));
static_assert(!desktop.rebalance(3399 * mib, 12336 * mib));
static_assert(!desktop.rebalance(2937 * mib, 0));
static_assert(desktop.rebalance(1279 * mib, 0));
static_assert(desktop.smaller_budget(12772 * mib, 2937 * mib) == 12509 * mib);
static_assert(desktop.smaller_budget(64 * mib, 0) == 0);
static_assert(CacheGuard{512*mib, 512*mib}.trigger() == 512*mib);
static_assert(CacheGuard{1024*mib, 1000*mib}.trigger() == 1012*mib);
constexpr auto max_budget = std::size_t(-1);
static_assert(desktop.weight_limit(24000*mib, 11000*mib, 13000*mib, 16072*mib, max_budget) == 12872*mib);
static_assert(desktop.weight_limit(24000*mib, 11000*mib, 9500*mib, 16072*mib, max_budget) == 9372*mib);
static_assert(desktop.weight_limit(24000*mib, 11000*mib, 13000*mib, 12000*mib, max_budget) == 8800*mib);
static_assert(desktop.weight_limit(24000*mib, 11000*mib, 13000*mib, 16072*mib, 8192*mib) == 8192*mib);
static_assert(desktop.weight_limit(24000*mib, 11000*mib, 13000*mib, 16072*mib, 0) == 0);
static_assert(desktop.weight_limit(8192*mib, 10000*mib, 700*mib, 5000*mib, max_budget) == 0);
static_assert(desktop.weight_limit(8192*mib, 1000*mib, 700*mib, 500*mib, max_budget) == 0);
static_assert(chunks(28000*mib, 10000, 3900, 4096, 0).tokens == 3900);
static_assert(chunks(28000*mib, 40000, 3900, 4096, 0).experts == 2048);
static_assert(chunks(28000*mib, 66000, 3900, 4096, 0).tokens == 1024);
static_assert(chunks(8000*mib, 10000, 3900, 4096, 0).experts == 1024);
static_assert(chunks(28000*mib, 10000, 3900, 4096, 1).tokens == 512);
static_assert(chunks(28000*mib, 10000, 3900, 4096, 2).experts == 256);
static_assert(chunks(28000*mib, 10000, 128, 4096, 2).tokens == 128);

int main() {
  if (pin_cap({}, "49152") != 49152*mib || pin_cap(16384*mib, "49152") != 16384*mib ||
      pin_cap(0, "49152") != 0 || pin_cap({}, "0") || pin_cap({}, "bad") ||
      pin_cap({}, "512m") || pin_cap({}, "4294967296") || pin_cap({}, "")) return 1;
  for (int i = 0; i <= 32768; ++i) {
    const auto free = i*mib;
    const auto cap = desktop.weight_limit(28000*mib, 10000*mib, 14500*mib, free, max_budget);
    if (cap > 14500*mib || cap > left(free, desktop.target)) return 2;
    if (desktop.rebalance(free, 12772*mib) && desktop.smaller_budget(12772*mib, free) >= 12772*mib) return 3;
  }
  std::puts("PASS: desktop pressure, live pool, pin cap, chunk limits and 32769 headroom scenarios");
}
