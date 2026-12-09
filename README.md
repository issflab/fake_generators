# Fake-speech generators (15) — install and run

> **3-speaker eval set:** see `dataset/README.md`. `./run.sh` does everything: with >= 230 GB free it installs all
> generators and runs them in parallel on every GPU; with less it falls back to `rolling.sh` (one at a time).

Code to install and run the 15 speech generators we used to make the fake half of our deepfake-detection
dataset. **No model weights are included**: the install script downloads each generator's official code (at the
exact commit we tested) and weights (at the exact revision we tested). The setup is the one that produced our
datasets, on Linux with RTX 3060 12 GB GPUs.

Use the output only to build **labelled** fake clips for detector research and keep the "fake" label wherever the
clips go. Do not make a real person's voice say things in a way that could mislead anyone.

## 1. Requirements

- Linux (Ubuntu 22.04/24.04), an NVIDIA GPU with 12 GB or more and a driver that supports CUDA 12.8 (570 or newer).
  Peak GPU memory per generator is in the table below; one generator runs at a time per GPU.
- About **190 GB** of free disk for all 15 generators (each has its own Python environment); the folder can be
  anywhere. Installing only some generators is fine (`./install_all.sh xtts f5tts`).
- Internet access (GitHub, Hugging Face, PyPI, pytorch.org).
- System packages: `sudo apt install -y git curl build-essential python3 python3-venv espeak-ng libsndfile1 ffmpeg`
- Optional: your own Hugging Face token in `HF_TOKEN` (or `~/.cache/huggingface/token`) if downloads get rate-limited.

## 2. Install

```bash
./install_all.sh                 # all 15 (hours; ~190 GB)   |   ./install_all.sh xtts f5tts   # only some
```

It runs, in order: `setup_tools.sh` (uv + hf CLI in `tools/`), `clone_repos.sh` (official repos at tested commits),
then every `generators/<name>/install.sh` (Python version, exact torch/library pins and workarounds, weights at
pinned revisions; log in `generators/<name>/install.log`), then `check_install.sh`.

`./check_install.sh [name ...]` can be run any time: it compares downloaded weights to the SHA-256 list of our
install (`generators/<name>/weights_sha256.txt`) and loads each model on the GPU (prints load time and memory).
A generator that fails to install does not stop the others; the summary lists which failed.

## 3. Make fakes

```bash
# voice cloning (TTS): one generator, one text
python3 generate.py --gen xtts --prompt target.wav --prompt-text "exact words spoken in target.wav" \
                    --text "Any sentence to say." --out-dir out

# every installed generator, many texts (one per line), on GPU 1
python3 generate.py --gen all --prompt target.wav --prompt-text "..." --text-file texts.txt --gpu 1

# voice conversion (rvc, seedvc): a recording of someone else is converted to the target voice
python3 generate.py --gen seedvc --prompt target.wav --source other_person.wav
```

- Results: `out/<generator>/<name>.wav`; logs and job files in `out/_jobs/`. Re-running continues where it stopped.
- `--gen` accepts one name, a comma list, `tts`, `vc` or `all` (the default). Unavailable ones are reported and skipped.
- **Prompt** = a clean recording of the target speaker, 3-15 s, one speaker only (the script converts it to 16 kHz mono).
  Our dataset used 3-15 s prompts cut from real recordings.
- **`--prompt-text`** must be the exact transcript of the prompt. It is required for cosyvoice2, f5tts, fishspeech,
  llasa, maskgct, ssrspeech, voxcpm2 and ignored by the others. (We transcribed with Whisper large-v3.)
- **MetaVoice** needs at least 30 s of reference: give several clips, `--prompt a.wav b.wav c.wav ...`
  (it joins them; every other generator uses only the first clip).
- Output is the raw generator output: the sample rate differs per generator (see table) and there is no trimming
  or loudness normalisation. Our dataset trimmed silence, kept 6-10 s clips, normalised to -23 LUFS and required
  at least 80 % speech; those steps are not part of this bundle.
- Texts: our fakes used 30-45 words per sentence so a clip came out at 6-10 s; very short texts give very short
  clips (some generators, e.g. Tortoise and Zonos, also sometimes produce clips that are too short or too long;
  we regenerated those, never cut them).

### RVC needs one model per target speaker

RVC converts any source voice into the voice it was trained on, so train one model per target speaker first
(we used 10-20 min of that speaker's clean speech, 200 epochs, about an hour on one GPU):

```bash
# put the speaker's wav files (any length, 10-20 min total) in a folder, then:
RVC_EXP=musk RVC_TRAINSET=/path/to/musk_wavs CUDA_VISIBLE_DEVICES=0 generators/rvc/.venv/bin/python generators/rvc/train_rvc.py
python3 generate.py --gen rvc --rvc-exp musk --source other_person.wav
```

The model lands in `generators/rvc/repo/assets/weights/<RVC_EXP>.pth`. For male targets use male source voices and
for female targets female ones (we used LibriTTS-R utterances as sources; Seed-VC likewise).

## 4. The 15 generators

Peak GPU memory and speed are what we measured on an RTX 3060. "Held out" = the generators we kept out of
training in our detection experiments; this does not matter for generating.

| Generator (`--gen` name) | Type | Output rate | Peak GPU | s per clip | Notes |
|---|---|---|---|---|---|
| Tortoise-TTS (`tortoise`) | TTS | 24 kHz | 6 GB | 15 | preset `ultra_fast` (set in `generators/tortoise/run_env`) |
| CosyVoice2-0.5B (`cosyvoice2`) | TTS | 24 kHz | 3 GB | 6 | needs prompt-text; a CUDA onnxruntime warning in the log is harmless |
| MetaVoice-1B (`metavoice`) | TTS | 24 kHz | 8.5 GB | 23 | needs ≥ 30 s reference |
| XTTS-v2 (`xtts`) | TTS | 24 kHz | 3 GB | 3.5 | |
| StyleTTS2 LibriTTS (`styletts2`) | TTS | 24 kHz | 2 GB | 0.5 | held out |
| F5-TTS v1 Base (`f5tts`) | TTS | 24 kHz | 1 GB | 3 | needs prompt-text |
| MaskGCT (`maskgct`) | TTS | 24 kHz | 10 GB | 17 | needs prompt-text |
| Fish-Speech 1.5 (`fishspeech`) | TTS | 44.1 kHz | 2 GB | 9 | needs prompt-text |
| SSR-Speech English (`ssrspeech`) | TTS | 16 kHz | 11 GB | 8 | TTS mode only, no watermark; needs prompt-text |
| LLASA-1B (`llasa`) | TTS | 16 kHz | 9 GB | 15 | held out; needs prompt-text |
| IndexTTS-2 (`indextts2`) | TTS | 22.05 kHz | 6 GB | 10 | |
| VoxCPM2 (`voxcpm2`) | TTS | 48 kHz | 6.5 GB | 8 | needs prompt-text |
| Zonos v0.1 transformer (`zonos`) | TTS | 44.1 kHz | 5.5 GB | 13 | |
| RVC v2 (`rvc`) | voice conversion | 40 kHz | 2 GB | 3 | one trained model per speaker (above) |
| Seed-VC v1 (`seedvc`) | voice conversion | 22.05 kHz | 2 GB | 2.5 | held out; needs `--prompt` and `--source` |

Sources and revisions are pinned in `clone_repos.sh` (code) and in each `install.sh` (weights `--revision`).
The first run of a generator also downloads a few small helper models into `generators/<name>/hf_home/`.

### Licences (check before sharing outputs or models)

Several weights are non-commercial: XTTS-v2 (Coqui Public Model License), F5-TTS, MaskGCT and LLASA/X-codec2
(CC-BY-NC-4.0), Fish-Speech and SSR-Speech (CC-BY-NC-SA-4.0). Seed-VC is GPL-3.0. IndexTTS-2 has its own
use agreement that restricts using outputs to improve other AI models. Tortoise, CosyVoice2, MetaVoice, VoxCPM2,
Zonos and the RVC base models are Apache-2.0 or MIT. StyleTTS2's pretrained model asks that listeners are told
the speech is synthetic.

## 5. What changed compared with our internal setup

Only what was needed to run outside our machine: `env.sh` finds its own folder instead of a fixed path;
`runner.py` has an optional heartbeat file; the RVC wrapper and trainer take the model name (`RVC_EXP`) and
training folder (`RVC_TRAINSET`) instead of a fixed speaker name; Hugging Face downloads are pinned to the revisions
we tested. The generator wrappers and install scripts are otherwise the files we used.

## 6. Layout

```
install_all.sh  setup_tools.sh  clone_repos.sh  check_install.sh  generate.py
generators/env.sh  generators/runner.py
generators/<name>/install.sh  wrapper.py  weights_sha256.txt      (+ run_env, overrides.txt for tortoise; train_rvc.py for rvc)
```
