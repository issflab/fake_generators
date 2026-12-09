#!/usr/bin/env bash
set -euxo pipefail; source $(dirname $0)/../env.sh; gen_env zonos
# README install: `uv sync` with the repo's uv.lock (first attempt used torch 2.8 via pip -e: the speaker-embedding
# model then failed with a cpu/cuda device mismatch inside torchaudio; the locked versions work)
cd $D/repo
UV_PROJECT_ENVIRONMENT=$D/.venv $UV sync --frozen
$UV pip install -p $D/.venv/bin/python --no-deps -e $D/repo   # README: uv pip install -e .
$HF download Zyphra/Zonos-v0.1-transformer --revision 9d8331fc49cb5ba8aad2bb56cafd809c66598f4e --local-dir $D/ckpt/Zonos-v0.1-transformer
$HF download Zyphra/Zonos-v0.1-speaker-embedding --revision 9fe3dbdc3c703a8cf7141b2d0f550f6d55f67260
