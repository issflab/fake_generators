#!/usr/bin/env bash
set -euxo pipefail; source $(dirname $0)/../env.sh; gen_env tortoise
$UV venv -p 3.10 $D/.venv
pipi --extra-index-url $(torch_idx cu121) torch==2.4.1 torchaudio==2.4.1
# setup.py install_requires (deepspeed is optional for inference and is not installed)
# setup.py pins tokenizers==0.14.0, which transformers==4.31.0 cannot use (<0.14); override to 0.13.3
pipi --extra-index-url $(torch_idx cu121) torch==2.4.1 torchaudio==2.4.1 --override $D/overrides.txt -e $D/repo
$HF download Manmay/tortoise-tts --revision 50672670cecf2265aa61edb4eef5d1a293a8a373 --local-dir $D/ckpt/tortoise-tts
