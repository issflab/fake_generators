#!/usr/bin/env bash
set -euxo pipefail; source $(dirname $0)/../env.sh; gen_env rvc
$UV venv -p 3.12 $D/.venv
# README (Python 3.12, CUDA 12.8): torch 2.7.1+cu128, then requirments_cu128_py312.txt from the official
# PyPI / PyTorch indexes instead of the default PKU/NJU mirrors (the README lists them as equivalent).
grep -v -E "^--index-url|^-i |FreeSimpleGUI|sounddevice" $D/repo/requirments_cu128_py312.txt > $D/reqs.txt
pipi --extra-index-url $(torch_idx cu128) torch==2.7.1+cu128 torchaudio==2.7.1+cu128 -r $D/reqs.txt
cd $D/repo
$HF download lj1995/VoiceConversionWebUI --revision main --include "hubert_base/*" --local-dir assets
$HF download lj1995/VoiceConversionWebUI rmvpe.pt --revision main --local-dir assets/rmvpe
$HF download lj1995/VoiceConversionWebUI --revision main --include "pretrained_v2/*" --local-dir assets
$HF download lj1995/VoiceConversionWebUI mute.zip --revision main --local-dir .model-downloads
$PY -m zipfile -e .model-downloads/mute.zip logs
