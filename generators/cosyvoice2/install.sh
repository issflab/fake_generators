#!/usr/bin/env bash
set -euxo pipefail; source $(dirname $0)/../env.sh; gen_env cosyvoice2
$UV venv -p 3.10 $D/.venv
# requirements.txt minus TensorRT / DeepSpeed (optional inference accelerators, multi-GB) and the
# onnxruntime-gpu private index (CPU onnxruntime is enough: only the small campplus/speech-tokenizer ONNX models use it)
grep -v -E "^(--|#)|tensorrt|deepspeed|onnxruntime" $D/repo/requirements.txt > $D/reqs.txt
echo "onnxruntime-gpu==1.18.0" >> $D/reqs.txt
# openai-whisper==20231117 builds from source and needs pkg_resources: build it without isolation
pipi "setuptools<81" wheel
pipi --extra-index-url $(torch_idx cu121) --no-build-isolation-package openai-whisper -r $D/reqs.txt
$HF download FunAudioLLM/CosyVoice2-0.5B --revision eec1ae6c79877dbd9379285cf8789c9e0879293d --local-dir $D/ckpt/CosyVoice2-0.5B
