#include "models/magi2/config.h"
#include <iostream>
#include <filesystem>
int wmain(int argc, wchar_t **argv) {
  if (argc!=2) return 2;
  try {
    const std::filesystem::path path(argv[1]);
    const tela::Safetensors file(path);
    if (path.extension()==".tmap") {
      auto k=path.filename()=="ear.tmap" ? "transformers.layers.0.pre_norm.gamma" : "encoder.conv1.weight";
      if (!file.has(k)) return 3;
      std::cout<<"map tensors="<<file.names().size()<<" first_bytes="<<file.at(k).bytes<<"\n";
    } else {
      tela::models::magi2::QuantSummary quant;
      auto cfg=tela::models::magi2::Config::load(file,&quant);
      std::cout<<"magi2 layers="<<cfg.num_layers<<" experts="<<cfg.moe_total_experts()
        <<" shards="<<file.shard_count()<<" tensors="<<file.names().size()
        <<" dense="<<int(quant.dense_format)<<" moe="<<int(quant.moe_w13_format)<<"\n";
    }
  } catch (const std::exception& e) { std::cerr<<e.what()<<"\n"; return 1; }
}
