#!/usr/bin/env python3
"""Make fake speech of one target speaker with any of the 15 generators.  Standard library only.

  # voice cloning (TTS) with one generator, one text
  python3 generate.py --gen xtts --prompt target.wav --prompt-text "what is said in target.wav" \
                      --text "Any sentence to say." --out-dir out

  # every installed generator, many texts (one per line in texts.txt), on GPU 1
  python3 generate.py --gen all --prompt target.wav --prompt-text "..." --text-file texts.txt --gpu 1

  # voice conversion (rvc, seedvc): a source recording by someone else is converted to the target voice
  python3 generate.py --gen seedvc --prompt target.wav --source other_person.wav
  python3 generate.py --gen rvc --rvc-exp musk --source other_person.wav     # needs a trained model (README)

--gen: a generator name, a comma list, or  all | tts | vc.  Results: <out-dir>/<generator>/<name>.wav
(raw generator output: sample rate differs per generator, no trimming or loudness normalisation).
A re-run skips clips that already exist and continues where it stopped.

Prompt: a clean recording of the target speaker, 3-15 s, solo speech. prompt-text must be its exact transcript
(needed by cosyvoice2, f5tts, fishspeech, llasa, maskgct, ssrspeech, voxcpm2; ignored by the others).
MetaVoice needs >= 30 s of reference: pass several --prompt clips (it joins them; the other generators use
only the first clip).
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parent
GENS = ROOT / "generators"
TTS = ["tortoise", "cosyvoice2", "metavoice", "xtts", "styletts2", "f5tts", "maskgct", "fishspeech",
       "ssrspeech", "llasa", "indextts2", "voxcpm2", "zonos"]
VC = ["rvc", "seedvc"]
NEEDS_PROMPT_TEXT = {"cosyvoice2", "f5tts", "fishspeech", "llasa", "maskgct", "ssrspeech", "voxcpm2"}


def ffmpeg():
    for c in (ROOT / "tools" / "bin" / "ffmpeg", shutil.which("ffmpeg")):
        if c and Path(c).exists():
            return str(c)
    sys.exit("ffmpeg not found (run ./setup_tools.sh or: sudo apt install ffmpeg)")


def to_16k_mono(src, dst):
    """Every generator gets the prompt as 16 kHz mono 16-bit wav (LLASA and SSR-Speech require 16 kHz)."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([ffmpeg(), "-nostdin", "-y", "-loglevel", "error", "-i", str(src), "-ac", "1", "-ar", "16000",
                    "-c:a", "pcm_s16le", str(dst)], check=True)
    return dst


def seconds(path):
    with wave.open(str(path)) as w:
        return w.getnframes() / w.getframerate()


def join_wavs(parts, dst):
    import contextlib
    with contextlib.ExitStack() as st:
        ws = [st.enter_context(wave.open(str(p))) for p in parts]
        with wave.open(str(dst), "wb") as o:
            o.setparams(ws[0].getparams())
            for w in ws:
                o.writeframes(w.readframes(w.getnframes()))
    return dst


def short(s):
    return hashlib.sha1(s.encode()).hexdigest()[:8]


def run_generator(g, jobs, device_gpu, out_dir, rvc_exp):
    """Run the generator's runner.py inside that generator's own venv; returns (n_ok, n_failed)."""
    gdir = GENS / g
    py = gdir / ".venv" / "bin" / "python"
    wd = out_dir / "_jobs"; wd.mkdir(parents=True, exist_ok=True)
    jf, rf = wd / f"{g}.jobs.jsonl", wd / f"{g}.results.jsonl"
    jf.write_text("".join(json.dumps(j) + "\n" for j in jobs))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(device_gpu), CUDA_DEVICE_ORDER="PCI_BUS_ID", RVC_EXP=rvc_exp,
               PATH=f"{ROOT / 'tools' / 'bin'}:{os.environ['PATH']}")
    runenv = gdir / "run_env"              # e.g. tortoise: GEN_PRESET=ultra_fast
    if runenv.exists():
        for line in runenv.read_text().split():
            k, _, v = line.partition("="); env[k] = v
    # same per-generator settings the tested install used (HF cache inside the generator folder, espeak)
    env["HF_HOME"] = str(gdir / "hf_home")
    # torch.hub / whisper / other ~/.cache downloads also stay inside the generator folder (deleted with it)
    env["TORCH_HOME"] = str(gdir / "hf_home" / "torch")
    for ca in ("/etc/pki/tls/certs/ca-bundle.crt", "/etc/ssl/certs/ca-certificates.crt"):   # RHEL: uv Pythons miss it
        if "SSL_CERT_FILE" not in env and os.path.exists(ca):
            env["SSL_CERT_FILE"] = ca
    env["XDG_CACHE_HOME"] = str(gdir / "hf_home" / "xdg")
    env["HF_HUB_DISABLE_XET"] = "1"
    esp =subprocess.run(["bash", "-c", f"source {GENS}/env.sh; echo $PHONEMIZER_ESPEAK_LIBRARY; echo $ESPEAK_DATA_PATH"],
                         capture_output=True, text=True).stdout.splitlines()
    if len(esp) >= 2 and esp[0]:
        env["PHONEMIZER_ESPEAK_LIBRARY"], env["ESPEAK_DATA_PATH"] = esp[0], esp[1]
    log = wd / f"{g}.log"
    with open(log, "a") as lf:
        p = subprocess.run([str(py), str(GENS / "runner.py"), "--gen", g, "--jobs", str(jf), "--results", str(rf),
                            "--device", "cuda:0"], env=env, stdout=lf, stderr=subprocess.STDOUT)
    res = [json.loads(l) for l in open(rf)] if rf.exists() else []
    ok = sum(r["ok"] for r in res if r["job_id"] in {j["job_id"] for j in jobs})
    if p.returncode != 0 and not res:
        print(f"   {g}: runner exited {p.returncode} before any clip, see {log}")
    return ok, len(jobs) - ok, log


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gen", default="all", help="generator name(s), comma list, or all | tts | vc")
    ap.add_argument("--prompt", nargs="+", help="target-speaker recording(s), 3-15 s each")
    ap.add_argument("--prompt-text", default="", help="exact transcript of the (first) prompt clip")
    ap.add_argument("--text", action="append", default=[], help="text to say (repeatable)")
    ap.add_argument("--text-file", help="text file, one sentence per line")
    ap.add_argument("--source", action="append", default=[], help="voice conversion: recording(s) to convert (rvc, seedvc)")
    ap.add_argument("--out-dir", default="out")
    ap.add_argument("--gpu", default="0", help="GPU index (nvidia-smi)")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--rvc-exp", default="speaker", help="name of the trained RVC model (RVC_EXP used in training)")
    a = ap.parse_args()

    texts = list(a.text)
    if a.text_file:
        texts += [l.strip() for l in open(a.text_file) if l.strip()]
    names = {"all": TTS + VC, "tts": TTS, "vc": VC}.get(a.gen, None) or [x.strip() for x in a.gen.split(",")]
    for g in names:
        if g not in TTS + VC:
            sys.exit(f"unknown generator {g!r}; choose from {', '.join(TTS + VC)}")
    out_dir = Path(a.out_dir).resolve()
    prompts = []
    for i, p in enumerate(a.prompt or []):
        prompts.append(to_16k_mono(p, out_dir / "_prompts" / f"prompt{i}_{short(str(Path(p).resolve()))}.wav"))
    if prompts and prompts[0]:
        d = seconds(prompts[0])
        if not 2.5 <= d <= 20:
            print(f"warning: first prompt is {d:.1f} s; 3-15 s works best")
    meta_ref = None
    if len(prompts) > 1 or any(g == "metavoice" for g in names):
        meta_ref = join_wavs(prompts, out_dir / "_prompts" / "metavoice_ref.wav") if prompts else None

    summary = []
    for g in names:
        why = None
        if not (GENS / g / ".venv" / "bin" / "python").exists():
            why = "not installed (run ./install_all.sh " + g + ")"
        elif g in VC:
            if not a.source:
                why = "needs --source"
            elif g == "seedvc" and not prompts:
                why = "needs --prompt (target voice)"
        else:
            if not texts:
                why = "needs --text or --text-file"
            elif not prompts:
                why = "needs --prompt"
            elif g in NEEDS_PROMPT_TEXT and not a.prompt_text:
                why = "needs --prompt-text (transcript of the prompt)"
            elif g == "metavoice" and (meta_ref is None or seconds(meta_ref) < 30):
                why = "needs >= 30 s of reference: give several --prompt clips"
        if why:
            print(f"{g}: skipped, {why}")
            summary.append((g, "skipped", why))
            continue
        ref = str(meta_ref) if g == "metavoice" else (str(prompts[0]) if prompts else None)
        jobs = []
        if g in VC:
            for s in a.source:
                sp = to_16k_mono(s, out_dir / "_prompts" / f"source_{short(str(Path(s).resolve()))}.wav")
                name = f"{Path(s).stem}_{short(str(sp) + ref + str(a.seed))}" if ref else f"{Path(s).stem}_{short(str(sp))}"
                out = out_dir / g / f"{name}.wav"
                if not out.exists():
                    jobs.append({"job_id": f"{g}_{name}", "source_wav": str(sp), "prompt_wav": ref, "prompt_text": a.prompt_text,
                                 "out_path": str(out), "seed": a.seed})
        else:
            for t in texts:
                name = short(t + (ref or "") + str(a.seed) + a.prompt_text)
                out = out_dir / g / f"{name}.wav"
                if not out.exists():
                    jobs.append({"job_id": f"{g}_{name}", "text": t, "prompt_wav": ref, "prompt_text": a.prompt_text,
                                 "out_path": str(out), "seed": a.seed})
        if not jobs:
            print(f"{g}: all clips already exist")
            summary.append((g, "done", "already there"))
            continue
        print(f"{g}: generating {len(jobs)} clip(s) ...", flush=True)
        ok, bad, log = run_generator(g, jobs, a.gpu, out_dir, a.rvc_exp)
        print(f"{g}: {ok} ok, {bad} failed" + (f"  (details: {log})" if bad else ""), flush=True)
        summary.append((g, f"{ok} ok", f"{bad} failed" if bad else ""))
    print("\nsummary")
    for g, st, note in summary:
        print(f"  {g:11s} {st:8s} {note}")
    print(f"clips are in {out_dir}/<generator>/")


if __name__ == "__main__":
    main()
