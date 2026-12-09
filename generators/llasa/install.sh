#!/usr/bin/env bash
set -euxo pipefail; source $(dirname $0)/../env.sh; gen_env llasa
$UV venv -p 3.11 $D/.venv
# xcodec2 0.1.5 pins torch 2.5.0 (official usage on the Llasa-1B model card)
pipi --extra-index-url $(torch_idx cu121) torch==2.5.0 torchaudio==2.5.0 xcodec2==0.1.5 soundfile
$HF download HKUSTAudio/Llasa-1B --revision cef8ce6a6eea3b593c5b28868d2391ec15eb9058 --local-dir $D/ckpt/Llasa-1B
$HF download HKUSTAudio/xcodec2 --revision e412427ed30f0cf9d5e3c95562113deb10a32d03 --local-dir $D/ckpt/xcodec2 \
  --exclude "ckpt/*" --exclude "pytorch_model.bin" --exclude "*.pyc"   # only model.safetensors + config are loaded (saves 11.6 GB)
# latest torchao uses torch.int1 (torch>=2.6); xcodec2 pins torch 2.5.0 -> torchao 0.8.0
pipi torchao==0.8.0
# transformers must match torch 2.5 (>= 4.45.2 for xcodec2)
pipi transformers==4.47.1
pipi datasets==3.2.0   # newest datasets needs a newer huggingface_hub than transformers 4.47 allows
