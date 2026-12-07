#!/usr/bin/env bash
# Resumable model downloads for Phase 0, smallest and most-needed first.
# Run from the project root:  bash spikes/get_models.sh
# Every file is pinned to a repository commit. Safe to stop and run again.
set -u
get() { # repo revision file target-dir
  local out="models/$4/$3"
  mkdir -p "$(dirname "$out")"
  if [ -f "$out.done" ]; then return; fi
  echo "== $4/$3"
  if curl -L --fail --retry 20 --retry-delay 5 --retry-all-errors -C - --speed-limit 1000 --speed-time 60 -s -S -o "$out" "https://huggingface.co/$1/resolve/$2/$3"; then touch "$out.done"; else echo "   FAILED $out (run again to resume)"; fi
}
RF=63463b68b200177d1fea7015f11f3cebb0ba4eeb;  SB=d1114256522a37ffa257a0a58017348ab0058db2
SO=7881d8f282cbd7cdeac1aca6bed493a36d58e713;  FL=d59e079711c57174f29265539fb4cc9f0f335916
BG=4de13258303883538bd53b696b452bf8099f0858
for f in config.json preprocessor_config.json onnx/model_fp16.onnx; do get onnx-community/rfdetr_small-ONNX $RF $f rfdetr-small; done
for f in config.json preprocessor_config.json tokenizer.json tokenizer_config.json onnx/vision_model_fp16.onnx; do get onnx-community/siglip2-base-patch16-256-ONNX $SB $f siglip2-base; done
for f in config.json generation_config.json preprocessor_config.json processor_config.json tokenizer.json tokenizer_config.json added_tokens.json special_tokens_map.json vocab.json merges.txt onnx/embed_tokens_fp16.onnx onnx/encoder_model_fp16.onnx onnx/vision_encoder_fp16.onnx onnx/decoder_model_merged_fp16.onnx; do get onnx-community/Florence-2-base $FL $f florence2-base; done
get onnx-community/siglip2-base-patch16-256-ONNX $SB onnx/text_model_fp16.onnx siglip2-base
for f in config.json preprocessor_config.json tokenizer.json tokenizer_config.json special_tokens_map.json onnx/vision_model_fp16.onnx onnx/text_model_fp16.onnx; do get onnx-community/siglip2-so400m-patch16-256-ONNX $SO $f siglip2-so400m; done
for f in config.json tokenizer.json tokenizer_config.json special_tokens_map.json onnx/model_fp16.onnx; do get Xenova/bge-m3 $BG $f bge-m3; done
get onnx-community/rfdetr_small-ONNX $RF onnx/model.onnx rfdetr-small
get onnx-community/siglip2-base-patch16-256-ONNX $SB onnx/vision_model.onnx siglip2-base
for f in onnx/embed_tokens.onnx onnx/encoder_model.onnx onnx/vision_encoder.onnx onnx/decoder_model_merged.onnx; do get onnx-community/Florence-2-base $FL $f florence2-base; done
get onnx-community/siglip2-so400m-patch16-256-ONNX $SO onnx/vision_model.onnx siglip2-so400m
echo "ALL DONE"; du -sh models/*
