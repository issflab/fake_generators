#!/usr/bin/env bash
set -euxo pipefail; source $(dirname $0)/../env.sh; gen_env seedvc
$UV venv -p 3.10 $D/.venv
# requirements.txt pins (torch 2.4.0); the nightly-cu126 lines and GUI-only packages are skipped
grep -v -E "^(torch|torchvision|torchaudio) --pre|FreeSimpleGUI|sounddevice|gradio" $D/repo/requirements.txt > $D/reqs.txt
pipi --extra-index-url $(torch_idx cu121) -r $D/reqs.txt
