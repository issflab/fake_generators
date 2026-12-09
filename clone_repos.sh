#!/usr/bin/env bash
# Step 2: clone each generator's official repository at the exact commit it was tested with
# (into generators/<name>/repo). Usage: ./clone_repos.sh [name ...]   (default: all). Safe to re-run.
set -euo pipefail
cd "$(dirname "$0")"
GEN=$PWD/generators
# name  url  commit  [submodule paths needed]
REPOS="
cosyvoice2 https://github.com/FunAudioLLM/CosyVoice 074ca6dc9e80a2f424f1f74b48bdd7d3fea531cc third_party/Matcha-TTS
f5tts https://github.com/SWivid/F5-TTS 600e5fdfbf319f84735557aca80a7aaf60d487e6 src/third_party/BigVGAN
fishspeech https://github.com/fishaudio/fish-speech 58046eaa1a4cefb0c8cc3a3a667b34186ea02dde
indextts2 https://github.com/index-tts/index-tts d9e41aac89fd00b3d71497fddb287b7f24613712
maskgct https://github.com/open-mmlab/Amphion 26f6883110181f1dbfe95c70a7c7dbaf4de5f42a
metavoice https://github.com/metavoiceio/metavoice-src de3fa211ac4621e03a5f990651aeecc64da418f5
rvc https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI 81eed5e8f68b6bed1789f682fe78cdd324495afc
seedvc https://github.com/Plachtaa/seed-vc 51383efd921027683c89e5348211d93ff12ac2a8
ssrspeech https://github.com/WangHelin1997/SSR-Speech 097c3c4f8c08acd7b431f095fa0f10e3151075c1
styletts2 https://github.com/yl4579/StyleTTS2 5cedc71c333f8d8b8551ca59378bdcc7af4c9529
tortoise https://github.com/neonbjb/tortoise-tts 8a2563ecabe93c4fb626f876dd0c52c966edef2f
voxcpm2 https://github.com/OpenBMB/VoxCPM 300e4260b509066151d623dc9c0aa922cf82232b
xtts https://github.com/coqui-ai/TTS fa28f99f1508b5b5366539b2149963edcb80ba62
zonos https://github.com/Zyphra/Zonos bc40d98e1e1ab54fc65c483be127a90e3c7c0645
"
# (llasa has no repository: it is the xcodec2 pip package + Hugging Face weights.)
want=" $* "
echo "$REPOS" | while read -r name url commit subs; do
  [ -z "$name" ] && continue
  [ "$#" -gt 0 ] && [[ "$want" != *" $name "* ]] && continue
  d=$GEN/$name/repo
  if [ -d "$d/.git" ] && [ "$(git -C "$d" rev-parse HEAD 2>/dev/null)" = "$commit" ]; then echo "$name: already at $commit"; continue; fi
  echo "$name: cloning $url @ ${commit:0:10}"
  mkdir -p "$d"; git -C "$d" init -q
  git -C "$d" remote add origin "$url" 2>/dev/null || git -C "$d" remote set-url origin "$url"
  git -C "$d" fetch -q --depth 1 origin "$commit"
  git -C "$d" checkout -q FETCH_HEAD
  for s in $subs; do git -C "$d" submodule update --init --depth 1 "$s"; done
done
