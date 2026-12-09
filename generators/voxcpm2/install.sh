#!/usr/bin/env bash
set -euxo pipefail; source $(dirname $0)/../env.sh; gen_env voxcpm2
$UV venv -p 3.11 $D/.venv
pipi --extra-index-url $(torch_idx cu128) torch==2.8.0 torchaudio==2.8.0 torchcodec==0.7.0
pipi -e $D/repo
$HF download openbmb/VoxCPM2 --revision 7936080b41163874f38610f46f438e2c0757f9fd --local-dir $D/ckpt/VoxCPM2
