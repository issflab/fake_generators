#!/usr/bin/env bash
set -euxo pipefail; source $(dirname $0)/../env.sh; gen_env xtts
$UV venv -p 3.10 $D/.venv
pipi --extra-index-url $(torch_idx cu121) torch==2.4.1 torchaudio==2.4.1
pipi --extra-index-url $(torch_idx cu121) torch==2.4.1 torchaudio==2.4.1 -e $D/repo "transformers==4.40.2"
$HF download coqui/XTTS-v2 --revision 6c2b0d75eae4b7047358e3b6bd9325f857d43f77 --local-dir $D/ckpt/XTTS-v2
# librosa 0.10.0 imports pkg_resources (setuptools < 81); uv venvs have no setuptools
pipi "setuptools<81"
