#!/usr/bin/env bash
set -euxo pipefail; source $(dirname $0)/../env.sh; gen_env maskgct
$UV venv -p 3.10 $D/.venv
# models/tts/maskgct/requirements.txt (torch 2.0.1); Japanese/Chinese-only extras (pyopenjtalk, pykakasi,
# LangSegment) are dropped: English only, and pyopenjtalk needs a C build. openai-whisper/gradio/spaces/black are demo-only.
grep -v -E "pyopenjtalk|pykakasi|LangSegment|openai-whisper|gradio|spaces|black|^torch" $D/repo/models/tts/maskgct/requirements.txt > $D/reqs.txt
pipi --extra-index-url $(torch_idx cu118) torch==2.0.1 torchaudio==2.0.2 -r $D/reqs.txt soundfile safetensors
$HF download amphion/MaskGCT --revision 265c6cef07625665d0c28d2faafb1415562379dc --local-dir $D/ckpt/MaskGCT
$HF download facebook/w2v-bert-2.0 --revision da985ba0987f70aaeb84a80f2851cfac8c697a7b --local-dir $D/ckpt/w2v-bert-2.0
# Amphion utils/hparam.py imports six (not in requirements.txt)
pipi six
# g2p imports the Japanese/Chinese front-ends unconditionally: restore them
pipi pyopenjtalk pykakasi LangSegment==0.2.0   # 0.3.x removed setLangfilters, which g2p imports
# LangSegment 0.2.0 (only PyPI release) imports setLangfilters/getLangfilters, which its module does not define
# (known Amphion issue); drop the two names from the package __init__ in the venv
f=$($PY -c "import importlib.util as u; print(u.find_spec('LangSegment').submodule_search_locations[0])")/__init__.py
sed -i 's/,setLangfilters,getLangfilters//' $f
