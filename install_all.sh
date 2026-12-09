#!/usr/bin/env bash
# One command to set everything up.   ./install_all.sh            -> all 15 generators
#                                      ./install_all.sh xtts f5tts -> only these
# Needs: Linux, NVIDIA GPU + driver, git, python3 (with venv), build tools, espeak-ng, ffmpeg (see README.md).
# Total download is ~190 GB for all generators (venvs + weights); each one is independent.
set -uo pipefail
cd "$(dirname "$0")"
ALL="tortoise cosyvoice2 metavoice xtts styletts2 f5tts maskgct fishspeech ssrspeech llasa rvc seedvc indextts2 voxcpm2 zonos"
names=${*:-$ALL}
./setup_tools.sh || exit 1
./clone_repos.sh $names || exit 1
ok=""; bad=""
for g in $names; do
  echo "=================== installing $g ($(date +%H:%M:%S))"
  if bash generators/$g/install.sh > generators/$g/install.log 2>&1; then ok="$ok $g"; echo "$g: installed"
  else bad="$bad $g"; echo "$g: INSTALL FAILED, see generators/$g/install.log (tail below)"; tail -5 generators/$g/install.log; fi
done
echo; echo "installed:${ok:- none}"; echo "failed:${bad:- none}"
./check_install.sh $ok
