#!/usr/bin/env bash
set -euxo pipefail; source $(dirname $0)/../env.sh; gen_env f5tts
$UV venv -p 3.11 $D/.venv
pipi --extra-index-url $(torch_idx cu128) torch==2.8.0 torchaudio==2.8.0 torchcodec==0.7.0
pipi -e $D/repo
$HF download SWivid/F5-TTS --revision 84e5a410d9cead4de2f847e7c9369a6440bdfaca --include "F5TTS_v1_Base/*" --local-dir $D/ckpt
$HF download charactr/vocos-mel-24khz --revision 0feb3fdd929bcd6649e0e7c5a688cf7dd012ef21 --local-dir $D/ckpt/vocos-mel-24khz
