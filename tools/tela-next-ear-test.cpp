#include "core/safetensors.h"
#include <iostream>
#include <set>
#include <stdexcept>

int main(int argc, char** argv) {
  try {
    if (argc != 3) throw std::runtime_error("expected tensor path and prefix");
    tela::Safetensors st(argv[1], argv[2]);
    std::set<const std::byte*> addresses;
    std::size_t tensors = 0;
    for (const auto& name : st.names()) {
      const auto& view = st.at(name);
      if (view.dtype != tela::Dtype::f32) throw std::runtime_error("unexpected dtype");
      if (view.bytes) {
        ++tensors;
        addresses.insert(view.data);
        const auto values = tela::read_as<float>(st, name);
        if (values.size() * sizeof(float) != view.bytes) throw std::runtime_error("bad tensor size");
      }
    }
    std::cout << tensors << ' ' << addresses.size() << '\n';
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
