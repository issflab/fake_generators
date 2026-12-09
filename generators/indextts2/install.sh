#!/usr/bin/env bash
set -euxo pipefail; source $(dirname $0)/../env.sh; gen_env indextts2
cd $D/repo
UV_PROJECT_ENVIRONMENT=$D/.venv $UV sync --python 3.11 --frozen
$HF download IndexTeam/IndexTTS-2 --revision 740dcaff396282ffb241903d150ac011cd4b1ede --local-dir $D/ckpt/IndexTTS-2
