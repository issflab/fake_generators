# 3-speaker evaluation set: real and fake clips

Real and fake clips of the **same 3 speakers**. Reals are cut from YouTube videos, and fakes are made by
14 zero-shot generators (13 TTS + Seed-VC) cloning those speakers. Everything is driven by `build_dataset.py`,
on top of the bundle's generators (see `../README.md` for the generators themselves).

Use the output only as **labelled** data for deepfake-detection research, and keep the "fake" label wherever the
clips go.

---------------------------------------------------------------------------------------------------------------

## 1. What this package already contains

The first run (Dec 2026, one A100) is included, so nothing has to be downloaded from YouTube again:

| Path | What |
|---|---|
| `dataset/speakers.json` | the config: 3 speakers (spk01 m, spk02 f, spk03 m), their 10 YouTube videos, counts, generator list |
| `dataset/work/audio/` | audio extracted from the 10 videos (16 kHz mono WAV) |
| `dataset/work/asr/`, `work/diar/` | Whisper large-v3 word-level transcripts and pyannote diarization per video |
| `dataset/work/plan.json` | real-clip candidates, prompts, text pool and VC sources per speaker |
| `dataset/work/prompts/`, `work/vc_src/` | cut prompt clips and voice-conversion source clips |
| `dataset/work/reals.json` | the real clips that were made |
| `dataset/work/pilot_state.json`, `work/fake_state.json` | the state of every fake "slot" (which generator, text, prompt, status) |
| `dataset/out/real/` | 420 real clips (140 per speaker) |
| `dataset/out/fake/` | 412 fake clips (8 of 420 slots failed: duration out of range) |
| `dataset/out/pilot/` | 42 pilot clips (3 per generator) for listening checks |
| `dataset/out/metadata.csv` | one row per real and fake clip |
| `generators/<name>/ROLLED_DONE` | marks generators already finished by `rolling.sh` |

**Git repo vs. data tarball:** the git repo has the code, config and all small files above (JSON, transcripts,
`metadata.csv`), but **no audio** (`*.wav`). The audio (`work/audio`, `work/prompts`, `work/vc_src`, `out/`)
comes in the data tarball `fake_generators_bundle_handoff_2026-12-09.tar.gz`. Unpack it over the checkout before
running anything. It contains the same `fake_generators_bundle/` folder, so run this from the folder that
*contains* the checkout:

```bash
git clone <repo-url> fake_generators_bundle
tar -xzf fake_generators_bundle_handoff_2026-12-09.tar.gz     # adds the WAVs into fake_generators_bundle/
```

Without the WAVs, generation fails because the prompts are missing. The alternative is to rebuild them from
YouTube: move `dataset/work/` and `dataset/out/` away and start over (section 7).

**Not included** (recreated by the install scripts): Python envs (`.venv`), model weights, `tools/`,
`dataset/hf_home/` (Whisper and pyannote models), install logs and `dataset/work/gen_raw/` (raw generator output).

---------------------------------------------------------------------------------------------------------------

## 2. Requirements

- **Linux** with an **NVIDIA GPU of 12 GB or more** and a driver that supports CUDA 12.8 (570 or newer).
  It was tested on Ubuntu 22.04/24.04 (RTX 3060) and RHEL 8 (A100 40 GB).
- **Disk:**
  - rolling mode: at least **~50 GB** free (the largest generator ~25 GB + pipeline env ~10 GB + data ~2 GB)
  - full mode: **~230 GB** free (all generators at once, ~190 GB)
- **Internet:** GitHub, Hugging Face, PyPI, pytorch.org (and YouTube, only for a new download).
- **System packages:**
  ```bash
  # Ubuntu / Debian
  sudo apt install -y git curl build-essential python3 python3-venv espeak-ng libsndfile1 ffmpeg
  # RHEL / Rocky / Fedora (EPEL needed for espeak-ng; ffmpeg is installed automatically if missing)
  sudo dnf install -y git curl gcc gcc-c++ make python3 espeak-ng libsndfile
  ```
  For new YouTube downloads, yt-dlp also needs a JavaScript runtime: `deno` or `node` on the PATH.
- **Hugging Face token** (your own, in `HF_TOKEN` or `~/.cache/huggingface/token`):
  - needed only for the `analyze` stage (new videos). On the Hugging Face website, accept the terms of
    `pyannote/speaker-diarization-3.1` and `pyannote/segmentation-3.0`.
  - also helps if downloads get rate-limited.
  - The included data is already analyzed, so the token is optional when you reuse it.

The scripts handle RHEL quirks themselves: the CA bundle for uv's Pythons and the espeak-ng path in `/usr/lib64`.
All caches stay inside the bundle folder, never in `~/.cache`.

---------------------------------------------------------------------------------------------------------------

## 3. Make the fakes: one command

```bash
cd fake_generators_bundle
./run.sh
```

`run.sh` does every step in order:
1. Detects the GPUs.
2. Sets up `tools/` (uv, hf CLI, ffmpeg) and the pipeline env `dataset/.venv`.
3. Runs any data stage whose output is missing: download → analyze → plan → reals.
4. Picks a mode from the free disk space:

| Mode | When | What it does |
|---|---|---|
| **full** | ≥ 230 GB free | installs **all** generators and keeps them; checks each loads; makes the pilot and all fakes with **one generator per GPU in parallel** on every GPU; writes metadata |
| **rolling** | less | `rolling.sh`: for each generator in turn: install → load check → pilot + its fakes → **delete** → next. Only one generator is on disk at a time, and only one GPU is used |

Options (environment variables and arguments):

```bash
MODE=full ./run.sh               # force a mode: full | rolling
GPUS=0,1,2,3 ./run.sh            # which GPUs (default: every GPU with >= 12 GB; MIN_GPU_GB=.. to change)
FULL_MIN_GB=200 ./run.sh         # free-space threshold for choosing full mode (default 230)
./run.sh xtts f5tts              # only these generators
CFG=/path/to/other.json ./run.sh # another config
```

Expected time on one A100: the rolling run of all 14 generators took ~4 h, most of it installing. Full mode on
several GPUs is mostly install time (hours, ~190 GB download), then generation in parallel.

Everything is **resumable**. Re-run the same command after a crash or a stop, and finished clips are kept.

### What happens with the included data

- download / analyze / plan / reals are **skipped**, because their outputs are in `dataset/work/`.
- rolling mode skips generators that have `generators/<name>/ROLLED_DONE`. With everything done, it only writes
  metadata.
- full mode installs every generator, then only **retries the failed slots** (the 8 out-of-range clips).
  Finished clips are not touched.

To make a new set instead, see section 7.

---------------------------------------------------------------------------------------------------------------

## 4. Make the fakes: step by step

This is what `run.sh` does, for running or debugging one stage at a time:

```bash
cd fake_generators_bundle
./setup_tools.sh                     # uv + hf CLI (+ static ffmpeg if missing) in tools/        (once)
dataset/setup_env.sh                 # pipeline env dataset/.venv: torch, pyannote, faster-whisper, yt-dlp (once)
export HF_TOKEN=hf_...               # only for 'analyze' on new videos

P="dataset/.venv/bin/python dataset/build_dataset.py --config dataset/speakers.json --gpus 0"
$P download      # YouTube audio -> work/audio/<video_id>.wav (16 kHz mono); skips videos already there
$P analyze       # Whisper large-v3 word timestamps + pyannote diarization -> work/asr/, work/diar/
$P plan          # real/reserve blocks, real candidates, prompts, text pool, VC sources -> work/plan.json
                 #   prints how many reals/prompts/texts each speaker has: check that there are enough
$P reals         # cut + process the real clips -> out/real/, work/reals.json
```

Then the generators, in **one** of these two ways:

```bash
# (a) little disk: one generator at a time (installs, generates, deletes)
GPU=0 ./rolling.sh                   # all 14
GPU=0 ./rolling.sh xtts f5tts        # only some;  KEEP=1 ./rolling.sh xtts  keeps it installed
                                     # MIN_FREE_GB (default 40) = stop if less free disk than this

# (b) enough disk: install everything, then run all generators in parallel, one per GPU
./install_all.sh tortoise cosyvoice2 metavoice xtts styletts2 f5tts maskgct fishspeech \
                 ssrspeech llasa indextts2 voxcpm2 zonos seedvc
./check_install.sh                   # weights checksums + each model loads on the GPU
P="dataset/.venv/bin/python dataset/build_dataset.py --config dataset/speakers.json --gpus 0,1,2,3"
$P pilot         # 3 test clips per generator -> out/pilot/  (LISTEN to these before trusting a generator)
$P fakes         # all fake slots, with regeneration -> out/fake/
```

Finally:

```bash
$P metadata      # out/metadata.csv (real + fake)
```

`build_dataset.py` options: `--gpus 0,1,..` (generators run in parallel, one per GPU), `--gen a,b` (pilot/fakes/
reset: only these generators), `--seed N` (plan randomness, default 0), `--work DIR`, `--out DIR`.

---------------------------------------------------------------------------------------------------------------

## 5. The config: `speakers.json`

```json
{
  "n_real_per_speaker": 140,          // real clips per speaker
  "n_fake_per_speaker": 140,          // fake clips per speaker, spread evenly over the generators (here 10 each)
  "generators": ["tortoise", "cosyvoice2", ...],   // which generators get slots (rvc is always excluded)
  "speakers": [
    {"speaker": "spk01", "gender": "m", "videos": [
      {"url": "https://www.youtube.com/watch?v=...", "setting": "interview"},
      {"url": "...", "setting": "speech", "diar_speaker": "SPEAKER_01"}   // optional, see below
    ]}
  ]
}
```

(Comments are for explanation only: JSON itself must not contain them. See `speakers.example.json`.)

- Use **several videos per speaker from different settings** (interview, speech, TV, outdoor...), so that real
  and fake clips are not all from one recording condition.
- `diar_speaker`: by default the target is the person who talks most in a video. If that is not the target
  speaker, look in `work/diar/<video_id>.json` for the right label, set it here, and re-run `plan` and everything
  after it.
- `gender` is used to pick same-gender source voices for voice conversion.
- **The fake counts are fixed the first time `pilot`/`fakes` runs** (the slots are written to
  `work/*_state.json`). Changing `n_fake_per_speaker` later has no effect until you start the fakes over
  (section 7).

---------------------------------------------------------------------------------------------------------------

## 6. Output

```
dataset/out/real/<clip_id>.wav     real clips
dataset/out/fake/<clip_id>.wav     fake clips
dataset/out/pilot/<clip_id>.wav    pilot clips (not in metadata.csv; index in work/pilot_state.json)
dataset/out/metadata.csv           clip_id,label,speaker,video_id,generator,duration
```

- Every clip: 16 kHz mono WAV, 6–10 s, −23 LUFS, passed once through Opus 128 kbps. Reals and fakes get
  identical processing, so the codec or loudness does not give away the label.
- `clip_id` is an opaque hash: the file name does not reveal the label or generator.
- `video_id` of a fake = the video its voice prompt came from.
- `generator` is empty for reals.
- Per-slot details (text, prompt, WER, seed tries, failure reason) are in `work/fake_state.json`.

Check progress at any time:

```bash
dataset/.venv/bin/python - <<'PY'
import json, collections
st = json.load(open("dataset/work/fake_state.json"))
c = collections.Counter((s["generator"], s["status"]) for s in st["slots"])
for (g, s), n in sorted(c.items()): print(f"{g:11s} {s:7s} {n}")
PY
```

---------------------------------------------------------------------------------------------------------------

## 7. Checking, redoing, starting over

- **Listen to `out/pilot/`** for each generator. The pilot printout and `work/pilot_state.json` give the
  generator for each `clip_id`.
- **Redo one generator** (bad quality, or after fixing its install):
  ```bash
  $P reset --gen xtts                  # deletes its pilot + fake clips; its old texts are never reused
  ./rolling.sh xtts                    # rolling mode, or with it installed:  $P pilot --gen xtts && $P fakes --gen xtts
  $P metadata
  ```
- **Retry failed slots:** re-run `fakes` (or `run.sh`). Failed slots of installed generators are retried with
  new seeds and texts.
- **Make more fakes / change counts for the same speakers:**
  1. Change `n_fake_per_speaker`.
  2. `rm dataset/work/fake_state.json`
  3. `rm -r dataset/out/fake`
  4. `rm generators/*/ROLLED_DONE`
  5. Run `./run.sh`.

  Texts used by the pilot stay excluded. The text pool is limited by the reserve speech in the videos: `plan`
  prints the pool size, so add videos if it runs out ("pool exhausted" in the state).
- **New speakers / a completely new set:**
  1. Move `dataset/work/` and `dataset/out/` somewhere else.
  2. `rm generators/*/ROLLED_DONE`
  3. Write a new `dataset/speakers.json`.
  4. `export HF_TOKEN=...`
  5. `./run.sh`

---------------------------------------------------------------------------------------------------------------

## 8. Troubleshooting

| Problem | Where to look / what to do |
|---|---|
| a generator fails to install | `generators/<name>/install.log`; the others continue. Re-run `./run.sh <name>` or `./rolling.sh <name>` after fixing |
| "produced nothing, stopping it" | the generator's run log: `dataset/work/gen_raw/_jobs/<name>.log`; then `$P reset --gen <name>` and run it again |
| a model does not load | `./check_install.sh <name>` (prints the error and checksum mismatches) |
| "only N GB free: stopping" | rolling mode needs `MIN_FREE_GB` (40) free before each install; free space or lower it |
| YouTube download fails | update yt-dlp (`dataset/.venv/bin/pip install -U yt-dlp`), install `deno` or `node`, or pass cookies |
| `analyze` 401/403 from Hugging Face | set `HF_TOKEN` and accept the pyannote model terms (section 2) |
| SSL errors in downloads (RHEL) | `generators/env.sh` sets `SSL_CERT_FILE`; check `/etc/pki/tls/certs/ca-bundle.crt` exists |
| GPU out of memory | use GPUs with ≥ 12 GB; one generator per GPU. Don't share a GPU with other jobs |
| espeak / phonemizer errors | install `espeak-ng` (StyleTTS2, SSR-Speech, Zonos, Tortoise need it) |

---------------------------------------------------------------------------------------------------------------

## 9. How the dataset rules are implemented

| Rule | Implementation |
|---|---|
| keep each speaker's own segments | pyannote 3.1 (VAD + diarization); target = person who talks most in the video, or `diar_speaker` in the config; any overlap with another speaker is removed |
| clips 6–10 s, saved with speaker and video ID | cut at Whisper word boundaries; `metadata.csv` |
| prompt never from a real clip; text never from a real clip's transcript | each video alternates 90 s "real" and "reserve" blocks; reals come only from real blocks, prompts/texts/VC sources only from reserve blocks |
| each sentence used once | whole sentences joined into chunks, deduplicated; a chunk is never reused, even after a failed attempt or in the pilot |
| fakes spread evenly over generators | for each speaker, slot k → generator k mod N, so every generator gets the same count per speaker |
| zero-shot VC only | Seed-VC (RVC is excluded); the source is reserve speech from another speaker in the set, same gender if possible |
| same processing for reals and fakes | 16 kHz mono → trim edge silence → −23 LUFS → Opus 128 kbps → WAV |
| 6–10 s only; regenerate, never cut | a fake out of range gets a new seed (after 3 tries, or if it is far off: a new text sized to that generator's pace) |
| WER > 30 % dropped | Whisper large-v3 on the processed fake; it is regenerated the same way |
| 3 test clips per generator | `out/pilot/`, made first for each generator. In rolling mode its fakes follow straight away (the generator is deleted afterwards), so listen afterwards and redo a bad one |
