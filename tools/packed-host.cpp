// CPU-only checks for the packed MAGI-2 weight decoders.
// Build with the native source directory on the include path, for example
// cl /EHsc /O2 /std:c++17 /I<source>/native/src packed-host.cpp
#include "kernels/linear/magi_packed.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {
using tela::packed::Codec;
using tela::packed::decode16;
using tela::packed::row_bytes;
using Byte = std::uint8_t;

std::size_t nchecks = 0;
void check(const char* name, const int pos, float result, float expected) {
  ++nchecks;
  if (result == expected) return;
  std::fprintf(stderr, "FAIL %s index %d: %.9g, expected %.9g\n", name, pos,
               static_cast<double>(result), static_cast<double>(expected));
  std::exit(1);
}

// Use distinguishable, exactly representable values to expose both a wrong
// index and a wrong vector lane. Relative scales change every quant group.
std::array<float, 2048> make_table() {
  std::array<float, 2048> t{};
  for (int i = 0; i < 2048; ++i) t[i] = (float(i) + 1.0f) / 512.0f;
  return t;
}
const auto table = make_table();
constexpr float scales[] = {0.125f, 4.0f, 1.25f, 0.5f, 1.0f};

void strides() {
  for (int k : {512, 2048, 6144, 8192}) {
    check("int4c stride", k, float(row_bytes(Codec::int4c,k)), float(k/2));
    check("qtip2 stride", k, float(row_bytes(Codec::qtip2,k)), float(k/4));
    check("qtip15 stride", k, float(row_bytes(Codec::qtip15,k)), float(k*3/16));
    check("e8p stride", k, float(row_bytes(Codec::e8p2,k)), float(k/8));
    check("w3a8 stride", k, float(row_bytes(Codec::w3a8,k)), float(k*3/8));
  }
}

void int4c() {
  Byte row[256];
  for (int i = 0; i < 256; ++i) row[i] = Byte(i);
  for (int k = 0; k < 512; k += 16) {
    float got[16]{};
    decode16(Codec::int4c, row, nullptr, k, 512, nullptr, 1.0f, got);
    for (int i = 0; i < 16; ++i) {
      int code = (i % 2 ? (k + i)/32 : ((k + i)/2) % 16);
      check("int4c signed", k+i, got[i], float(code < 8 ? code : code - 16));
    }
  }
}

// Sequential reference, deliberately independent of the decoder's random
// access logic. A symbol selects a pair using the previous 6 or 7 state bits.
void trellis(Codec codec, int cols) {
  const bool q2 = codec == Codec::qtip2;
  const char* name = q2 ? "qtip2 trellis" : "qtip15 trellis";
  const int base = q2 ? 16 : 8;
  const int bytes = cols * (q2 ? 4 : 3) / 16;
  std::vector<Byte> data(5 * bytes, 0);
  std::vector<float> want(cols);
  unsigned seed = 57;
  for (int r = 0; r < 5; ++r) {
    Byte* row = data.data() + r * bytes;
    int state = 0;
    for (int i = 0; i < cols/2; ++i) {
      seed = seed * 1664525u + 1013904223u;
      const int symbol = r == 0 ? base-1 : r == 1 ? 0 : int(seed >> 24) % base;
      if (q2) {
        row[i/2] |= Byte(symbol * (i % 2 ? 16 : 1));
      } else {
        // High bit first, including symbols that straddle two bytes.
        for (int b = 0; b < 3; ++b) {
          const int pos = i * 3 + b;
          if (symbol & (4 >> b)) row[pos/8] |= Byte(128 >> (pos%8));
        }
      }
      const int edge = base * state + symbol;
      state = edge % (1024 / base);
      for (int t = 0; t < 2; ++t) {
        want[2*i+t] = table[2*edge+t] * scales[(i/32 + r) % 5];
      }
    }
    // Reverse order emulates tiles decoded independently by different threads.
    for (int k = cols-16; k >= 0; k -= 16) {
      float got[16]{};
      decode16(codec, row, nullptr, k, cols, table.data(), scales[(k/64+r)%5], got);
      for (int t = 0; t < 16; ++t) check(name, r*cols+k+t, got[t], want[k+t]);
    }
  }
}

void trellis_boundaries() {
  // At k=64 a new scale begins, but the trellis remembers the previous byte.
  Byte row[128]{};
  float got[16]{};
  for (int prev = 0; prev < 256; ++prev) {
    row[15] = Byte(prev);
    for (int b = 0; b < 256; ++b) {
      row[16] = Byte(b);
      decode16(Codec::qtip2, row, nullptr, 64, 512, table.data(), 2.0f, got);
      int state = 0;
      for (int symbol : {prev%16, prev/16}) state = (16*state+symbol)%64;
      for (int step = 0; step < 2; ++step) {
        const int e = state * 16 + (step ? b / 16 : b % 16);
        state = e % 64;
        for (int i = 0; i < 2; ++i)
          check("qtip2 byte transition", prev*256+b, got[step*2+i], table[e*2+i]*2.0f);
      }
    }
  }
  for (int e = 0; e < 1024; ++e) {
    row[11] = Byte(128 + e/8);
    row[12] = Byte((e%8)*32);
    decode16(Codec::qtip15, row, nullptr, 64, 512, table.data(), 4.0f, got);
    for (int i = 0; i < 2; ++i)
      check("qtip15 transition", e, got[i], table[e*2+i]*4.0f);
  }
}

void e8p() {
  Byte codes[256]{}, signs[256]{};
  for (int mask = 0; mask < 256; ++mask) {
    for (int i = 0; i < 256; ++i) {
      codes[i] = Byte(i);
      signs[i] = Byte(mask);
    }
    for (int k = 0; k < 2048; k += 16) {
      float got[16]{};
      float factor = scales[(k/64)%5];
      decode16(Codec::e8p2, codes, signs, k, 2048, table.data(), factor, got);
      for (int t = 0; t < 16; ++t) {
        int bits = mask;
        for (int b = 0; b < t%8; ++b) bits /= 2;
        const float mag = table[k+t] * factor;
        check("e8p code/sign", k+t, got[t], bits % 2 ? -mag : mag);
      }
    }
  }
}

float rne(float x) {
  const float y = std::abs(x);
  int n = int(y);
  const float frac = y - float(n);
  if (frac > 0.5f || (frac == 0.5f && n%2)) ++n;
  return (x < 0 ? -1.0f : 1.0f) * float(std::min(n,127));
}

void w3a8(int cols) {
  const float lut[8] = {-200,-5,-3,-1,1,3,5,200};
  std::vector<Byte> row(cols*3/8, 0);
  std::vector<int> symbols(cols);
  for (int i = 0; i < cols; ++i) {
    int c = symbols[i] = (i*3 + i/8) % 8;
    row[i/4] |= Byte((c%4) * (1 << (i%4*2)));
    if (c >= 4) row[cols/4 + i/8] |= Byte(1 << (i%8));
  }
  for (int k = 0; k < cols; k += 16) {
    float got[16]{};
    const float factor = scales[(k/16)%5];
    decode16(Codec::w3a8,row.data(),nullptr,k,cols,lut,factor,got);
    for (int i = 0; i < 16; ++i)
      check("w3a8 planes/RNE/saturation", k+i, got[i], rne(lut[symbols[k+i]]*factor));
  }
}
}  // namespace

int main() {
  strides();
  int4c();
  for (int k : {512,2048,6144}) {
    trellis(Codec::qtip2,k);
    trellis(Codec::qtip15,k);
    w3a8(k);
  }
  trellis_boundaries();
  e8p();
  std::printf("PASS packed MAGI-2 host: %zu checks, INT4C QTIP2 QTIP1.5 E8P2 W3A8\n", nchecks);
}

