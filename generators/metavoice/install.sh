#!/usr/bin/env bash
set -euxo pipefail; source $(dirname $0)/../env.sh; gen_env metavoice
$UV venv -p 3.10 $D/.venv
# README "pip" route: requirements.txt, torch 2.2.1, pip install -e .
pipi -r $D/repo/requirements.txt
pipi --extra-index-url $(torch_idx cu121) torch==2.2.1 torchaudio==2.2.1
pipi --no-deps -e $D/repo
$HF download metavoiceio/metavoice-1B-v0.1 --revision d7237c5cb970da187623738f2957b338f3b0889a --local-dir $D/ckpt/metavoice-1B-v0.1
# requirements.txt misses two pyproject runtime deps (the README route overrides audiocraft's torch pin, so a full resolve is impossible)
pipi python-dotenv posthog
