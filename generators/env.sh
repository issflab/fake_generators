# Sourced by every generators/<name>/install.sh. Everything lives inside this bundle folder (PROJ).
export PROJ="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export GEN=$PROJ/generators
export UV=$PROJ/tools/.venv/bin/uv
export UV_CACHE_DIR=$PROJ/tools/uv_cache
export UV_PYTHON_INSTALL_DIR=$PROJ/tools/pythons
export UV_LINK_MODE=hardlink
export HF=$PROJ/tools/.venv/bin/hf
export HF_HUB_DISABLE_TELEMETRY=1
# espeak-ng (system package) is used by phonemizer in StyleTTS2, SSR-Speech, Zonos, Tortoise
for f in /usr/lib64/libespeak-ng.so.1 /usr/lib/x86_64-linux-gnu/libespeak-ng.so.1 /usr/lib/aarch64-linux-gnu/libespeak-ng.so.1 /usr/lib/libespeak-ng.so.1; do
  [ -e "$f" ] && export PHONEMIZER_ESPEAK_LIBRARY=$f && break
done
for d in /usr/lib/x86_64-linux-gnu/espeak-ng-data /usr/lib/aarch64-linux-gnu/espeak-ng-data /usr/share/espeak-ng-data /usr/lib/espeak-ng-data; do
  [ -d "$d" ] && export ESPEAK_DATA_PATH=$d && break
done
export PATH=$PROJ/tools/bin:$PATH
# per-generator HF cache so every auto-downloaded sub-model stays inside generators/<name>/
gen_env() { export NAME=$1 D=$GEN/$1; export HF_HOME=$D/hf_home; export PY=$D/.venv/bin/python; }
torch_idx() { echo "https://download.pytorch.org/whl/$1"; }
pipi() { $UV pip install -p $PY --index-strategy unsafe-best-match "$@"; }
export UV_HTTP_TIMEOUT=300 UV_CONCURRENT_DOWNLOADS=4
# Optional: a Hugging Face token (your own) is only needed if a download is rate-limited or a model is gated.
export HF_TOKEN=${HF_TOKEN:-$(cat "$HOME/.cache/huggingface/token" 2>/dev/null || true)}
export HF_HUB_DISABLE_XET=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
# uv's standalone Pythons do not find the system CA store on RHEL/Fedora: urllib downloads (nltk, torch.hub) fail
if [ -z "${SSL_CERT_FILE:-}" ]; then
  for f in /etc/pki/tls/certs/ca-bundle.crt /etc/ssl/certs/ca-certificates.crt; do
    if [ -f "$f" ]; then export SSL_CERT_FILE=$f; break; fi
  done
fi
true   # GPU indices = nvidia-smi indices
