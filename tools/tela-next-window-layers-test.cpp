// Host-only protocol checks. Compile with the updated native/src tree on
// the include path. This test substitutes the log sink, no model or GPU.
#include "models/magi2/window_layers.h"

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

using tela::models::magi2::studio::WindowLayers;
using tela::model::BlockEvent;

static std::vector<std::string> emitted;
static bool break_log = false;
static std::size_t checked = 0;

namespace tela {
void write_stderr_locked(std::string_view bytes) {
  if (break_log) throw std::runtime_error("simulated log failure");
  emitted.emplace_back(bytes);
}
}  // namespace tela

static void check(bool ok) {
  if (!ok) throw std::runtime_error("unexpected layer event");
}

static void schedule(int windows, int steps, int seq, int layers, bool stream = false) {
  WindowLayers observer(true, static_cast<std::size_t>(windows), steps, seq, layers);
  check(observer.enabled());
  check(!observer.should_cancel());
  check(observer.on_step_x0({}) == tela::model::StepAction::continue_);
  const int n = std::clamp(seq, 0, steps);
  int unit = 0;
  auto forward = [&](int wi, int step, const char* phase) {
    emitted.clear();
    // Re-evaluations for conditioning/substeps may not regress the counter.
    for (int repeat = 0; repeat < 3; ++repeat) {
      observer.begin(static_cast<std::size_t>(wi), step);
      for (int l = 1; l <= layers; ++l) {
        const BlockEvent e{step + 1, steps, l, layers};
        observer.on_block(e);
        observer.on_block(e);
        if (l > 1) observer.on_block({step + 1, steps, l - 1, layers});
      }
    }
    check(emitted.size() == static_cast<std::size_t>(layers));
    for (int l = 1; l <= layers; ++l) {
      char expected[128];
      const int len = std::snprintf(expected, sizeof(expected), "@TELA_WINDOW %s %d %d %d %d %d %d %d\n",
                                    phase, wi + 1, windows, step + 1, n, unit, l, layers);
      check(len > 0 && static_cast<std::size_t>(len) < sizeof(expected));
      check(emitted[static_cast<std::size_t>(l - 1)] == expected);
      if (stream) std::fputs(expected, stdout);
      ++checked;
    }
    ++unit;
  };
  for (int wi = 0; wi < windows; ++wi)
    for (int i = 0; i < n; ++i) forward(wi, i, "seq");
  for (int i = n; i < steps; ++i)
    for (int wi = 0; wi < windows; ++wi) forward(wi, i, "mix");
  check(unit == windows * steps);
}

static void safety() {
  emitted.clear();
  for (auto o : {WindowLayers(false, 2, 16, 16, 40), WindowLayers(true, 1, 16, 16, 40),
                 WindowLayers(true, 1025, 16, 16, 40), WindowLayers(true, 2, 0, 16, 40),
                 WindowLayers(true, 2, 1000, 16, 40), WindowLayers(true, 2, 16, 16, 0),
                 WindowLayers(true, 2, 16, 16, 10000)}) {
    check(!o.enabled());
    o.begin(0, 0);
    o.on_block({1, 16, 1, 40});
  }
  WindowLayers o(true, 2, 16, 16, 40);
  o.on_block({1, 16, 1, 40});
  o.begin(0, 0);
  for (const BlockEvent& event : {BlockEvent{2, 16, 1, 40}, BlockEvent{1, 15, 1, 40},
                                  BlockEvent{1, 16, 1, 41}, BlockEvent{1, 16, -1, 40},
                                  BlockEvent{1, 16, 0, 40}, BlockEvent{1, 16, 41, 40}})
    o.on_block(event);
  // Skipped evaluations and graph replays have no block events.
  o.begin(1, 0);
  o.begin(0, 0);
  o.on_block({1, 16, 1, 40});
  o.begin(2, 0);
  o.on_block({1, 16, 1, 40});
  o.begin(std::numeric_limits<std::size_t>::max(), 0);
  o.on_block({1, 16, 1, 40});
  o.begin(1, 16);
  o.on_block({17, 16, 1, 40});
  o.begin(1, -1);
  o.on_block({0, 16, 1, 40});
  check(emitted.empty());
  o.begin(1, 0);
  o.on_block({1, 16, 4, 40});
  check(emitted.size() == 1 && emitted[0] == "@TELA_WINDOW seq 2 2 1 16 16 4 40\n");
  break_log = true;
  o.on_block({1, 16, 5, 40});
  break_log = false;
  o.begin(1, 1);
  o.on_block({2, 16, 6, 40});
  check(!o.enabled() && emitted.size() == 1);
  WindowLayers max(true, 1024, 999, 0, 9999);
  max.begin(1023, 998);
  max.on_block({999, 999, 9999, 9999});
  check(emitted.back() == "@TELA_WINDOW mix 1024 1024 999 0 1022975 9999 9999\n");
}

int main(int argc, char** argv) {
  if (argc == 2 && std::string_view(argv[1]) == "--seq") {
    schedule(2, 16, 16, 40, true);
    return 0;
  }
  if (argc == 2 && std::string_view(argv[1]) == "--mix") {
    schedule(3, 5, 2, 40, true);
    return 0;
  }
  safety();
  for (int steps : {1, 2, 3, 5, 16, 64})
    for (int windows : {2, 3, 6, 12})
      for (int seq : {-1, 0, 1, steps / 2, steps - 1, steps, steps + 1})
        schedule(windows, steps, seq, 40);
  schedule(1024, 1, 0, 1);
  std::printf("PASS %zu verified submissions: seq, mix, overlap transition, duplicate evaluations, bounds, skipped work, sink failure\n", checked);
}
