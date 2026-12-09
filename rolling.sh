#!/usr/bin/env bash
# Rolling install: one generator at a time  ->  install -> load check -> pilot (3 clips) + its share of the fakes
# -> verify -> delete its venv, weights, repo and caches -> next.  Only one generator is on disk at any time.
#
#   ./rolling.sh                      # all 14 zero-shot generators, in the order below
#   ./rolling.sh xtts f5tts           # only these (e.g. to redo one after listening to its pilot)
#   GPU=1 ./rolling.sh                # GPU index (default 0)
#   KEEP=1 ./rolling.sh xtts          # do not delete afterwards
#
# Needs first: dataset/setup_env.sh, and the dataset stages download, analyze, plan, reals (see dataset/README.md).
# A generator whose install fails is skipped (its slots wait); an error while generating stops the loop and the
# generator stays installed so its log can be read.  Finished generators get generators/<name>/ROLLED_DONE.
set -uo pipefail
cd "$(dirname "$0")"
ROOT=$PWD
source generators/env.sh
GPU=${GPU:-0}
CFG=${CFG:-$ROOT/dataset/speakers.json}
MIN_FREE_GB=${MIN_FREE_GB:-40}      # refuse to install with less free space than this
LIMIT_GB=${LIMIT_GB:-50}            # warn if the bundle folder grows past this
DPY=$ROOT/dataset/.venv/bin/python
P="$DPY $ROOT/dataset/build_dataset.py --config $CFG --gpus $GPU"

# ordered by torch build, so the shared uv cache is reused inside a group and cleared between groups
ORDER="xtts:cu121-241 styletts2:cu121-241 fishspeech:cu121-241 tortoise:cu121-241 seedvc:cu121-240
cosyvoice2:cu121-other metavoice:cu121-221 llasa:cu121-250 f5tts:cu128-280 voxcpm2:cu128-280
maskgct:cu118-201 ssrspeech:cu118-201 indextts2:uvlock-indextts2 zonos:uvlock-zonos"

[ -x "$DPY" ] || { echo "run dataset/setup_env.sh first"; exit 1; }
[ -f "$ROOT/dataset/work/plan.json" ] || { echo "run the dataset stages download, analyze, plan, reals first"; exit 1; }
[ -f "$ROOT/dataset/work/reals.json" ] || { echo "run the 'reals' stage first"; exit 1; }
./setup_tools.sh >/dev/null || exit 1

want=" $* "
free_gb() { df -BG --output=avail "$ROOT" | tail -1 | tr -dc 0-9; }
used_gb() { du -s -BG "$ROOT" 2>/dev/null | cut -f1 | tr -dc 0-9; }
cleanup() {   # everything heavy of one generator; install.log, wrapper and install script stay
  local d=$GEN/$1
  rm -rf "$d/.venv" "$d/ckpt" "$d/hf_home" "$d/repo" "$d/reqs.txt" "$d/models" "$d/nltk_data"
}
prev_group=""
for item in $ORDER; do
  g=${item%%:*}; grp=${item#*:}
  [ "$#" -gt 0 ] && [[ "$want" != *" $g "* ]] && continue
  if [ "$#" -eq 0 ] && [ -f "$GEN/$g/ROLLED_DONE" ]; then echo "$g: done earlier, skipped"; continue; fi
  echo "=================== $g  ($(date '+%F %T'))"
  if [ -n "$prev_group" ] && [ "$grp" != "$prev_group" ]; then
    echo "torch group changed ($prev_group -> $grp): clearing uv cache"; $UV cache clean >/dev/null 2>&1 || rm -rf "$UV_CACHE_DIR"
  fi
  prev_group=$grp
  f=$(free_gb)
  if [ "$f" -lt "$MIN_FREE_GB" ]; then echo "only ${f} GB free (< $MIN_FREE_GB): stopping"; exit 1; fi

  export XDG_CACHE_HOME=$GEN/$g/hf_home/xdg TORCH_HOME=$GEN/$g/hf_home/torch   # keep ~/.cache (on /home) clean
  if [ ! -x "$GEN/$g/.venv/bin/python" ]; then
    ./clone_repos.sh "$g" || { echo "$g: clone failed"; cleanup "$g"; continue; }
    if ! bash "generators/$g/install.sh" > "generators/$g/install.log" 2>&1; then
      echo "$g: INSTALL FAILED (generators/$g/install.log):"; tail -5 "generators/$g/install.log"; cleanup "$g"; continue
    fi
  fi
  echo "$g: installed, bundle folder now $(used_gb) GB, $(free_gb) GB free on disk"
  [ "$(used_gb)" -gt "$LIMIT_GB" ] && echo "WARNING: bundle folder is over ${LIMIT_GB} GB"
  GPU=$GPU ./check_install.sh "$g"

  $P pilot --gen "$g" || { echo "$g: pilot stage crashed: generator left installed"; exit 1; }
  $P fakes --gen "$g" || { echo "$g: fakes stage crashed: generator left installed"; exit 1; }

  # count this generator's finished slots
  summary=$($DPY - "$ROOT/dataset/work" "$g" <<'PY'
import json, sys
from pathlib import Path
w, g = Path(sys.argv[1]), sys.argv[2]
out = []
for name in ("pilot_state.json", "fake_state.json"):
    st = json.loads((w / name).read_text()) if (w / name).exists() else {}
    sl = [s for s in st.get("slots", []) if s["generator"] == g]
    out.append(f"{name.split('_')[0]} {sum(s['status'] == 'done' for s in sl)}/{len(sl)}")
print(", ".join(out))
PY
)
  echo "$g: $summary done"
  echo "$summary  $(date '+%F %T')" > "$GEN/$g/ROLLED_DONE"
  if [ "${KEEP:-0}" = 1 ]; then echo "$g: KEEP=1, left installed"; else cleanup "$g"; echo "$g: deleted, $(free_gb) GB free"; fi
done
$UV cache clean >/dev/null 2>&1 || true
echo; echo "rolling run finished. Next: listen to dataset/out/pilot/, then: $P metadata"
