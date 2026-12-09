#!/usr/bin/env bash
set -euxo pipefail; source $(dirname $0)/../env.sh; gen_env styletts2
$UV venv -p 3.10 $D/.venv
pipi --extra-index-url $(torch_idx cu121) torch==2.4.1 torchaudio==2.4.1
pipi --extra-index-url $(torch_idx cu121) torch==2.4.1 torchaudio==2.4.1 -r $D/repo/requirements.txt phonemizer==3.3.0
$HF download yl4579/StyleTTS2-LibriTTS --revision 3aa7ba7f8f275ec13dce21682a61494c35089e2a --local-dir $D/ckpt/StyleTTS2-LibriTTS
# newest transformers rejects torch 2.4 ("requires the PyTorch library"); pin a 2024 release
pipi transformers==4.44.2
