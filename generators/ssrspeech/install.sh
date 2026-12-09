#!/usr/bin/env bash
set -euxo pipefail; source $(dirname $0)/../env.sh; gen_env ssrspeech
$UV venv -p 3.9 $D/.venv
# README environment (python 3.9): audiocraft from the repo, xformers 0.0.22 (=> torch 2.0.1), phonemizer 3.2.1,
# tensorboard 2.16.2, datasets 2.16.0, torchmetrics 0.11.1, huggingface_hub 0.22.2, nltk, num2words, opencc.
# whisperx/faster-whisper/gradio are only used to cut and re-transcribe prompts in the demo script: not installed.
pipi --extra-index-url $(torch_idx cu118) torch==2.0.1 torchaudio==2.0.2 xformers==0.0.22 \
  -e $D/repo/audiocraft phonemizer==3.2.1 tensorboard==2.16.2 datasets==2.16.0 torchmetrics==0.11.1 \
  huggingface_hub==0.22.2 "nltk>=3.8.1" num2words==0.5.13 opencc-python-reimplemented
$HF download westbrook/SSR-Speech-English --revision 6fb7d52f0de1d39b82b88c68c062f56333d4b469 --local-dir $D/ckpt/SSR-Speech-English
# phonemizer 3.2.1 imports pkg_resources (setuptools < 81)
pipi "setuptools<81"
pipi "numpy<2"   # torch 2.0.1 is built against NumPy 1.x
