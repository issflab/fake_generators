#!/usr/bin/env bash
set -euxo pipefail; source $(dirname $0)/../env.sh; gen_env fishspeech
$UV venv -p 3.10 $D/.venv
pipi --extra-index-url $(torch_idx cu121) torch==2.4.1 torchaudio==2.4.1
# all pyproject dependencies except pyaudio (needs portaudio headers; only used by the live-mic tools)
$PROJ/tools/.venv/bin/python -c 'import tomllib; d=tomllib.load(open("'"$D"'/repo/pyproject.toml","rb")); print("\n".join(x for x in d["project"]["dependencies"] if not x.lower().startswith("pyaudio")))' > $D/deps.txt
pipi --extra-index-url $(torch_idx cu121) torch==2.4.1 torchaudio==2.4.1 -r $D/deps.txt
pipi --no-deps -e $D/repo
$HF download fishaudio/fish-speech-1.5 --revision 275a984d33c33659e39eed41ff5bcd6e67517f4c --local-dir $D/ckpt/fish-speech-1.5
