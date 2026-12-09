#!/usr/bin/env bash
# Python environment for the dataset pipeline (download, ASR, diarization, processing, WER).
# Separate from the generator venvs. Needs ./setup_tools.sh to have run (for uv).  ~8 GB with models.
set -euo pipefail
cd "$(dirname "$0")"
source ../generators/env.sh
[ -x "$UV" ] || (cd .. && ./setup_tools.sh)
$UV venv -p 3.10 .venv
$UV pip install -p .venv/bin/python --index-strategy unsafe-best-match \
  --extra-index-url https://download.pytorch.org/whl/cu121 \
  "torch==2.4.0" "torchaudio==2.4.0" "pyannote.audio==3.3.2" "faster-whisper==1.1.1" \
  "huggingface_hub==0.25.2" "yt-dlp[default]" "pyloudnorm==0.1.1" "jiwer==3.0.5" "soundfile" "numpy<2"
echo "dataset env ready: dataset/.venv"
echo "pyannote/speaker-diarization-3.1 is gated: accept its terms on Hugging Face and put your token in HF_TOKEN."
