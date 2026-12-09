#!/usr/bin/env bash
# Step 1: the small tool environment (uv + hf CLI) that all install scripts use. Safe to re-run.
set -euo pipefail
cd "$(dirname "$0")"
source generators/env.sh
mkdir -p "$PROJ/tools/bin"
if [ ! -x "$UV" ]; then
  PYB=$(command -v python3.12 || command -v python3.11 || command -v python3.10 || echo python3)   # hf CLI needs >= 3.10
  "$PYB" -m venv "$PROJ/tools/.venv"
  "$PROJ/tools/.venv/bin/pip" install -q --upgrade pip
  "$PROJ/tools/.venv/bin/pip" install -q "uv==0.9.5" "huggingface_hub==2.4.0"
fi
if ! command -v ffmpeg >/dev/null 2>&1 && [ ! -x "$PROJ/tools/bin/ffmpeg" ]; then
  echo "ffmpeg not found: installing a static build (or run: sudo apt install ffmpeg)"
  "$PROJ/tools/.venv/bin/pip" install -q static-ffmpeg
  "$PROJ/tools/.venv/bin/python" - <<'PY'
import os, shutil, static_ffmpeg
static_ffmpeg.add_paths()
for n in ("ffmpeg", "ffprobe"):
    shutil.copy(shutil.which(n), os.path.join(os.environ["PROJ"], "tools", "bin", n))
PY
fi
echo "tools ready: uv $($UV --version), hf $($HF version 2>/dev/null | head -1), ffmpeg $(command -v ffmpeg)"
