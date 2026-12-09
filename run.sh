#!/usr/bin/env bash
# One entry point for the 3-speaker eval set. Picks the mode from the free disk space:
#
#   full    (>= FULL_MIN_GB free, default 230): install ALL generators once, keep them, run pilot + fakes with one
#           generator per GPU in parallel on every usable GPU, then write metadata.  Fastest; nothing is deleted.
#   rolling (less space): ./rolling.sh, one generator on disk at a time (install -> generate -> delete).
#
#   ./run.sh                     # auto
#   MODE=full ./run.sh           # force a mode (full | rolling)
#   GPUS=0,2 ./run.sh            # choose GPUs (default: every GPU with >= MIN_GPU_GB memory)
#   ./run.sh xtts f5tts          # only these generators
#
# The shipped dataset/work/ (audio, transcripts, diarization, plan, prompts, slot state) is reused: stages whose
# output is already there are skipped, and generators whose slots are all done just retry their failed slots.
set -uo pipefail
cd "$(dirname "$0")"
ROOT=$PWD
source generators/env.sh
CFG=${CFG:-$ROOT/dataset/speakers.json}
FULL_MIN_GB=${FULL_MIN_GB:-230}   # ~190 GB for all generators + pipeline env + headroom
MIN_GPU_GB=${MIN_GPU_GB:-12}
DPY=$ROOT/dataset/.venv/bin/python

free_gb() { df -BG --output=avail "$ROOT" | tail -1 | tr -dc 0-9; }

# ---- GPUs
command -v nvidia-smi >/dev/null || { echo "no nvidia-smi: an NVIDIA GPU is required"; exit 1; }
if [ -z "${GPUS:-}" ]; then
  GPUS=$(nvidia-smi --query-gpu=index,memory.total --format=csv,noheader,nounits |
         awk -F', *' -v m=$((MIN_GPU_GB * 1024)) '$2 >= m {printf "%s%s", s, $1; s=","}')
fi
[ -n "$GPUS" ] || { echo "no GPU with >= ${MIN_GPU_GB} GB memory found"; exit 1; }

# ---- mode
FREE=$(free_gb)
if [ -z "${MODE:-}" ]; then
  if [ "$FREE" -ge "$FULL_MIN_GB" ]; then MODE=full; else MODE=rolling; fi
fi
echo "free disk: ${FREE} GB, GPUs: $GPUS, mode: $MODE"

# ---- pipeline env and the data stages (skipped when their output is already in dataset/work)
./setup_tools.sh >/dev/null || exit 1
[ -x "$DPY" ] || dataset/setup_env.sh || exit 1
P="$DPY $ROOT/dataset/build_dataset.py --config $CFG --gpus $GPUS"
W=$ROOT/dataset/work
if [ ! -f "$W/plan.json" ]; then
  [ -n "${HF_TOKEN:-}" ] || echo "WARNING: HF_TOKEN empty; 'analyze' needs it (pyannote/speaker-diarization-3.1 is gated)"
  $P download && $P analyze && $P plan || exit 1
fi
[ -f "$W/reals.json" ] || $P reals || exit 1

if [ "$MODE" = rolling ]; then
  GPU=${GPUS%%,*} ./rolling.sh "$@" || exit 1     # rolling uses one GPU
  $P metadata; exit
fi
[ "$MODE" = full ] || { echo "MODE must be full or rolling"; exit 1; }

# ---- full: install everything that is missing, keep it
GENS=${*:-$($DPY -c 'import json,sys; print(" ".join(g for g in json.load(open(sys.argv[1]))["generators"] if g != "rvc"))' "$CFG")}
ok=""; bad=""
for g in $GENS; do
  if [ -x "$GEN/$g/.venv/bin/python" ]; then ok="$ok $g"; continue; fi
  echo "=================== installing $g ($(date '+%F %T')), $(free_gb) GB free"
  export XDG_CACHE_HOME=$GEN/$g/hf_home/xdg TORCH_HOME=$GEN/$g/hf_home/torch   # keep ~/.cache clean
  if ./clone_repos.sh "$g" && bash "generators/$g/install.sh" > "generators/$g/install.log" 2>&1; then
    ok="$ok $g"; echo "$g: installed"
  else
    bad="$bad $g"; echo "$g: INSTALL FAILED (generators/$g/install.log):"; tail -5 "generators/$g/install.log"
  fi
done
unset XDG_CACHE_HOME TORCH_HOME
$UV cache clean >/dev/null 2>&1 || true
echo "installed:${ok:- none}"; echo "failed:${bad:- none}"
[ -n "$ok" ] || exit 1
GPU=${GPUS%%,*} ./check_install.sh $ok

only=$(echo $ok | tr ' ' ',')
$P pilot --gen "$only" || exit 1
$P fakes --gen "$only" || exit 1
$P metadata
echo; echo "done. Listen to dataset/out/pilot/; to redo a generator: $P reset --gen <name> && $P fakes --gen <name>"
