// Compile with C++20 and native/src on the include path after applying the
// window preview and color patches. No GPU, model files or CUDA headers are required.
#include "models/magi2/window_preview_frames.h"
#include <cstdio>
#include <cstdlib>
#include <limits>

using namespace tela::models::magi2::studio::frames;
namespace colors = tela::models::magi2::studio::preview_color;
using Bytes = std::vector<std::uint8_t>;

#define CHECK(expr) do { if (!(expr)) { \
  std::fprintf(stderr, "line %d failed: %s\n", __LINE__, #expr); \
  std::exit(1); \
} } while (false)

static void check_bounds(Slice s) {
  CHECK(s.offset >= 0 && s.offset <= 40 && s.size() <= 48);
  CHECK(s.split >= s.begin && s.split <= s.end);
  int last = -1;
  for (int i = 0; i < s.size(); ++i) {
    const int t = s.time(i);
    CHECK(t > last && t < s.end);
    if (i < s.offset) CHECK(t < s.split);
    else CHECK(t >= s.split && t - s.begin < s.end - s.begin);
    last = t;
  }
  if (s.offset) CHECK(s.time(0) == 0);
  if (s.offset > 1) CHECK(s.time(s.offset - 1) == s.split - 1);
  if (s.count) CHECK(s.time(s.offset) == s.split);
  if (s.count > 1) CHECK(s.time(s.size() - 1) == s.end - 1);
}

static void check_timing() {
  for (int steps = 1; steps <= 64; ++steps) {
    for (int start = 0; start <= steps + 1; ++start) {
      std::vector<bool> expected(steps + 2);
      if (start > 0 && start <= steps) {
        for (int t = start; t <= steps; t += 2) expected[t] = true;
        expected[steps] = true;
      }
      for (int t = 0; t <= steps + 1; ++t) CHECK(due(start, t, steps) == expected[t]);
    }
  }
}

static void check_rgb() {
  // Two pixels and three timestamps catch temporal and channel-stride errors.
  std::vector<float> data(48 * 3 * 2);
  auto at = [&](int c, int t, int p) -> float& { return data[(c * 3 + t) * 2 + p]; };
  at(15, 1, 0) = 1.f;
  at(16, 1, 0) = -1.f;
  at(31, 1, 1) = 1.f;
  at(32, 1, 1) = -1.f;
  at(47, 2, 1) = 1.f;
  Bytes rgb;
  append(rgb, data.data(), 3, 1, 2);
  append(rgb, data.data(), 3, 2, 2);
  CHECK(rgb == Bytes({121,113,109, 128,116,101, 132,116,110, 121,118,111}));
  Bytes whole(3*6);
  colors::project(whole.data(),data.data(),6,6);
  CHECK(std::equal(rgb.begin(),rgb.end(),whole.begin()+6));
  at(0, 0, 0) = std::numeric_limits<float>::quiet_NaN();
  at(16, 0, 0) = std::numeric_limits<float>::infinity();
  at(32, 0, 0) = -std::numeric_limits<float>::infinity();
  rgb.clear();
  append(rgb, data.data(), 3, 0, 2);
  CHECK(rgb == Bytes({128,128,128, 132,116,110}));
  rgb.clear();
  append(rgb, data.data(), 3, 2, 2, 0.f);
  CHECK(rgb == Bytes(6,128));
  CHECK(colors::channel(3.f)==255 && colors::channel(-3.f)==0);
}

static void check_chronology(bool blend) {
  // A 4-frame overlap. Sequential sampling retains the pinned prefix.
  // Blending shows the active prediction starting at frame 12 instead.
  constexpr int times = 29, start = 12, length = times - start;
  const auto s = partial(start, blend ? start : 16, length, 1);
  CHECK(s.split == (blend ? 12 : 16) && s.offset == 8 && s.count == 8);
  std::vector<float> prefix(48 * times), weights(times), current(48 * length), packed(48 * s.count);
  // Use the latent slope to check chronology, plus a second latent to distinguish prefix and active data.
  auto ramp = [](int t) { return (t - 14) / 4.f; };
  for (int t = 0; t < times; ++t) {
    const float w = blend ? float((t % 4) + 1) / 4.f : 1.f;
    weights[t] = w;
    prefix[4 * times + t] = w * ramp(t);
    prefix[16 * times + t] = w * -1.f;
    if (t >= start) {
      current[4 * length + t - start] = ramp(t);
      current[16 * length + t - start] = 1.f;
    }
  }
  for (int i = 0; i < s.count; ++i)
    for (int c = 0; c < 48; ++c)
      packed[c * s.count + i] = current[c * length + s.time(s.offset + i) - start];

  Bytes out;
  for (int i = 0; i < s.size(); ++i) {
    const int t = s.time(i);
    if (i < s.offset) append(out, prefix.data(), times, t, 1, weights[t]);
    else if (blend) append(out, current.data(), length, t - start, 1);
    else append(out, packed.data(), s.count, i - s.offset, 1);
    const float source = i < s.offset ? -1.f : 1.f;
    CHECK(out[3*i] == colors::channel(0.0656f * ramp(t) + 0.0539f * source + 0.0317f));
    CHECK(out[3*i + 1] == colors::channel(0.0851f * ramp(t) + 0.0265f * source - 0.0878f));
    CHECK(out[3*i + 2] == colors::channel(0.0808f * ramp(t) + 0.0358f * source - 0.1388f));
    if (i) CHECK(out[3*i] > out[3*(i-1)]);
  }
}

int main() {
  check_timing();
  for (int n = 0; n <= 4096; ++n) {
    const auto s = complete(n);
    CHECK(!s.offset && s.count == std::min(n, 48));
    check_bounds(s);
  }
  for (int index : {0, 1, 2, 4, 5, 6, 63, 1023}) {
    for (int length = 1; length <= 129; ++length) {
      const int begin = index * (length - 1);
      for (int overlap = -1; overlap <= length + 1; ++overlap) {
        const auto s = partial(begin, begin + overlap, length, index);
        CHECK(s.split == begin + std::clamp(overlap, 0, length));
        CHECK(s.offset == std::min({index * 8, 40, s.split}));
        CHECK(s.count == std::min(8, length - std::clamp(overlap, 0, length)));
        check_bounds(s);
      }
    }
  }
  check_rgb();
  check_chronology(false);
  check_chronology(true);
  std::puts("Window preview timing, boundaries, overlap, colors, weights and chronology passed.");
}
