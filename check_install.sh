#!/usr/bin/env bash
# Checks installed generators: (1) weight files match the SHA-256 list of the tested install,
# (2) the model loads on the GPU (prints load seconds and GPU memory).  ./check_install.sh [name ...]
cd "$(dirname "$0")"
ALL="tortoise cosyvoice2 metavoice xtts styletts2 f5tts maskgct fishspeech ssrspeech llasa rvc seedvc indextts2 voxcpm2 zonos"
names=${*:-$ALL}
for g in $names; do
  d=generators/$g
  [ -x $d/.venv/bin/python ] || { echo "$g: not installed"; continue; }
  # checksum list entries are relative to generators/ or to generators/<name>/; only existing files are checked
  bad=$( (cd generators && sha256sum -c --ignore-missing $g/weights_sha256.txt 2>/dev/null; cd $g && sha256sum -c --ignore-missing weights_sha256.txt 2>/dev/null) | grep -c FAILED)
  if [ "$g" = rvc ]; then
    [ -f $d/repo/assets/rmvpe/rmvpe.pt ] && [ -f $d/repo/assets/pretrained_v2/f0G40k.pth ] && echo "rvc: base assets present, checksum mismatches=$bad (a model must be trained per speaker: see README)" || echo "rvc: base assets MISSING"
    continue
  fi
  echo -n "$g: checksum mismatches=$bad  "
  set -a; [ -f $d/run_env ] && source $d/run_env; set +a
  CUDA_VISIBLE_DEVICES=${GPU:-0} $d/.venv/bin/python generators/runner.py --gen $g --load-only 2>&1 | tail -1
done
