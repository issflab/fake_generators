#!/usr/bin/env python3
"""Build the generic evaluation set (real + fake clips of the same speakers).  Run with dataset/.venv/bin/python.

  build_dataset.py download   --config speakers.json      # YouTube audio -> work/audio/<video_id>.wav (16 kHz mono)
  build_dataset.py analyze    --config speakers.json      # Whisper large-v3 (word times) + pyannote VAD/diarization
  build_dataset.py plan       --config speakers.json      # real-clip candidates, prompts, texts, VC sources
  build_dataset.py reals      --config speakers.json      # process reals -> out/real/
  build_dataset.py pilot      --config speakers.json      # 3 clips per generator -> out/pilot/ (LISTEN to these)
  build_dataset.py fakes      --config speakers.json      # all fakes, with regeneration -> out/fake/
  build_dataset.py reset --gen xtts                       # discard a generator's clips (then ./rolling.sh xtts)
  build_dataset.py metadata   --config speakers.json      # out/metadata.csv

Leak rules (from the plan):
  * Each video's timeline is cut into blocks that alternate between "real" and "reserve". Real clips come only
    from real blocks; prompts, texts and VC sources come only from reserve blocks, so a prompt or text never
    overlaps a real clip.
  * Each text chunk (whole sentences, 14-30 words) ends up in at most one fake. A text whose attempt failed never
    reached the dataset, so it goes back to the pool (never to the same slot again).
  * Reals and fakes get exactly the same processing: 16 kHz mono -> trim edge silence -> -23 LUFS -> Opus 128 kbps
    -> WAV. Only clips of 6-10 s are kept; a fake that is too long or too short is regenerated, never cut.
  * Fakes with a Whisper WER above 30 % against their text are regenerated (new seed, then a new text).
  * File names are opaque hashes, so they do not show the label or generator.
"""
import argparse
import csv
import hashlib
import json
import random
import re
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
import os  # noqa: E402
# pipeline models (Whisper large-v3, pyannote) go to dataset/hf_home, not ~/.cache (generators set their own)
os.environ.setdefault("HF_HOME", str(HERE / "hf_home"))
os.environ.setdefault("TORCH_HOME", str(HERE / "hf_home" / "torch"))
sys.path.insert(0, str(HERE.parent))
import generate as G  # noqa: E402  (bundle's generate.py: run_generator, TTS/VC lists)

SR = 16000
BLOCK_S = 90.0               # length of the alternating real/reserve blocks
REAL_MIN, REAL_MAX = 6.0, 10.0
PROMPT_MIN, PROMPT_MAX = 5.0, 12.0
TEXT_MIN_W, TEXT_MAX_W = 14, 30     # text chunk sizes in the pool (whole sentences)
TEXT_START_W = (18, 26)              # first try: ~6-10 s at a normal pace (2.5-3 words/s); retries adapt per clip
WER_MAX = 0.30
TARGET_LUFS = -23.0
MAX_SEED_TRIES = 3           # per text, before switching to a new text
MAX_ROUNDS = 8


# ----------------------------------------------------------------------------- helpers
def load_cfg(p):
    cfg = json.loads(Path(p).read_text())
    for s in cfg["speakers"]:
        for v in s["videos"]:
            v.setdefault("id", video_id(v["url"]))
    return cfg


def video_id(url):
    m = re.search(r"(?:v=|youtu\.be/|shorts/)([\w-]{11})", url)
    if not m:
        sys.exit(f"cannot find a YouTube id in {url}")
    return m.group(1)


def opaque(s):
    return hashlib.sha1(s.encode()).hexdigest()[:12]


def jload(p, default=None):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else default


def jsave(p, obj):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp"); tmp.write_text(json.dumps(obj, indent=1)); tmp.replace(p)


def ffmpeg_decode(path):
    """Any audio file -> float32 mono 16 kHz numpy array."""
    raw = subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(path), "-ac", "1", "-ar", str(SR),
                          "-f", "f32le", "-"], check=True, capture_output=True).stdout
    return np.frombuffer(raw, dtype=np.float32).copy()


def norm_text(t):
    t = t.lower().replace("’", "'")
    t = re.sub(r"[^a-z0-9' ]+", " ", t)
    return re.sub(r"\s+", " ", t).strip()


# ----------------------------------------------------------------------------- processing (reals == fakes)
def trim_edges(x, pad=0.15, rel_db=-40.0):
    """Remove leading/trailing silence only (never speech): 20 ms frames below peak-40 dB, 150 ms kept."""
    f = int(0.02 * SR)
    n = len(x) // f
    if n == 0:
        return x
    e = 10 * np.log10(np.mean(x[: n * f].reshape(n, f) ** 2, axis=1) + 1e-12)
    voiced = np.where(e > e.max() + rel_db)[0]
    if len(voiced) == 0:
        return x
    a = max(0, voiced[0] * f - int(pad * SR)); b = min(len(x), (voiced[-1] + 1) * f + int(pad * SR))
    return x[a:b]


def process(x, out_wav, workdir):
    """x: float mono 16 kHz. Writes the final clip and returns its duration in seconds."""
    import pyloudnorm as pyln
    x = trim_edges(x)
    meter = pyln.Meter(SR)
    lufs = meter.integrated_loudness(x) if len(x) > 0.4 * SR else -70
    if np.isfinite(lufs) and lufs > -70:
        x = x * 10 ** ((TARGET_LUFS - lufs) / 20)
    peak = np.abs(x).max() if len(x) else 0
    if peak > 0.99:
        x = x * (0.99 / peak)
    workdir.mkdir(parents=True, exist_ok=True)
    tag = opaque(str(out_wav) + str(threading.get_ident()))
    pre, opus = workdir / f"{tag}.wav", workdir / f"{tag}.ogg"
    sf.write(pre, x, SR, subtype="PCM_16")
    subprocess.run(["ffmpeg", "-nostdin", "-y", "-loglevel", "error", "-i", str(pre), "-c:a", "libopus",
                    "-b:a", "128k", str(opus)], check=True)
    y = ffmpeg_decode(opus)
    y = y[: len(x)] if len(y) >= len(x) else np.pad(y, (0, len(x) - len(y)))   # undo codec padding (a few ms)
    out_wav = Path(out_wav); out_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(out_wav, np.clip(y, -1, 1), SR, subtype="PCM_16")
    pre.unlink(); opus.unlink()
    return len(y) / SR


# ----------------------------------------------------------------------------- stage: download
def stage_download(cfg, work):
    import yt_dlp
    (work / "dl").mkdir(parents=True, exist_ok=True)
    for s in cfg["speakers"]:
        for v in s["videos"]:
            dst = work / "audio" / f"{v['id']}.wav"
            if dst.exists():
                continue
            print(f"download {s['speaker']} {v['id']}")
            with yt_dlp.YoutubeDL({"format": "bestaudio/best", "outtmpl": str(work / "dl" / "%(id)s.%(ext)s"),
                                   "quiet": True, "noplaylist": True,
                                   # YouTube now needs a JS challenge solver: deno (default) or node, if installed
                                   "js_runtimes": {"deno": {}, "node": {}}}) as y:
                info = y.extract_info(v["url"], download=True)
                src = Path(y.prepare_filename(info))
            dst.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(["ffmpeg", "-nostdin", "-y", "-loglevel", "error", "-i", str(src), "-ac", "1", "-ar",
                            str(SR), "-c:a", "pcm_s16le", str(dst)], check=True)
            src.unlink()


# ----------------------------------------------------------------------------- stage: analyze
_ASR = None


def asr_model(device="cuda"):
    global _ASR
    if _ASR is None:
        from faster_whisper import WhisperModel
        _ASR = WhisperModel("large-v3", device=device, compute_type="float16")
    return _ASR


def transcribe(path, words=True):
    segs, _ = asr_model().transcribe(str(path), language="en", beam_size=5, word_timestamps=words,
                                     condition_on_previous_text=False)
    segs = list(segs)
    if not words:
        return " ".join(s.text.strip() for s in segs)
    return [{"w": w.word.strip(), "s": round(w.start, 3), "e": round(w.end, 3)} for s in segs for w in s.words]


def stage_analyze(cfg, work):
    import os
    import torch
    from pyannote.audio import Pipeline
    diar = None
    for s in cfg["speakers"]:
        for v in s["videos"]:
            wav = work / "audio" / f"{v['id']}.wav"
            a, d = work / "asr" / f"{v['id']}.json", work / "diar" / f"{v['id']}.json"
            if not a.exists():
                print(f"whisper {v['id']}"); jsave(a, transcribe(wav))
            if not d.exists():
                if diar is None:
                    diar = Pipeline.from_pretrained("pyannote/speaker-diarization-3.1",
                                                    use_auth_token=os.environ.get("HF_TOKEN"))
                    diar.to(torch.device("cuda"))
                print(f"diarize {v['id']}")
                ann = diar(str(wav))
                jsave(d, [{"s": round(t.start, 3), "e": round(t.end, 3), "spk": k}
                          for t, _, k in ann.itertracks(yield_label=True)])


# ----------------------------------------------------------------------------- stage: plan
def target_regions(diar, forced=None):
    """Regions where only the target speaker talks (target turns minus any overlap with others)."""
    tot = {}
    for t in diar:
        tot[t["spk"]] = tot.get(t["spk"], 0) + t["e"] - t["s"]
    tgt = forced or max(tot, key=tot.get)
    mine = sorted((t["s"], t["e"]) for t in diar if t["spk"] == tgt)
    others = sorted((t["s"], t["e"]) for t in diar if t["spk"] != tgt)
    merged = []
    for s, e in mine:                                      # merge pauses < 0.3 s
        if merged and s - merged[-1][1] < 0.3:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    out = []
    for s, e in merged:                                    # subtract other speakers
        cur = [(s, e)]
        for os_, oe in others:
            if oe <= s or os_ >= e:
                continue
            cur = [p for a, b in cur for p in ((a, min(b, os_)), (max(a, oe), b)) if p[1] - p[0] > 0.05]
        out += cur
    return tgt, tot, out


def split_blocks(regions):
    """Cut regions at block edges; block k is 'real' if k is even, 'reserve' if odd."""
    res = {"real": [], "reserve": []}
    for s, e in regions:
        while s < e:
            k = int(s // BLOCK_S); edge = min(e, (k + 1) * BLOCK_S)
            res["real" if k % 2 == 0 else "reserve"].append((s, edge)); s = edge
    return res


def cut_at_words(regions, words, lo, hi, rng):
    """Clips inside regions that start/end on word boundaries, lo..hi seconds (incl. 50 ms pads)."""
    clips = []
    for rs, re_ in regions:
        ws = [w for w in words if w["s"] >= rs and w["e"] <= re_]
        i = 0
        while i < len(ws):
            target = rng.uniform(lo + 0.3, hi - 0.3)
            best = None
            for j in range(i, len(ws)):
                d = ws[j]["e"] - ws[i]["s"] + 0.1
                if d > hi:
                    break
                if d >= lo and (best is None or abs(d - target) < abs(best[1] - target)):
                    best = (j, d)
            if best is None:
                i += 1; continue
            j = best[0]
            clips.append({"s": max(rs, ws[i]["s"] - 0.05), "e": min(re_, ws[j]["e"] + 0.05),
                          "text": " ".join(w["w"] for w in ws[i:j + 1])})
            i = j + 1
    return clips


def split_long(sent):
    """A sentence over TEXT_MAX_W words (run-on speech, sparse Whisper punctuation) is split at commas/semicolons
    into clauses of at most TEXT_MAX_W words; a stretch with no such break is dropped."""
    if len(sent) <= TEXT_MAX_W:
        return [sent]
    out, cur, last_break = [], [], -1
    for w in sent:
        cur.append(w)
        if re.search(r"[,;:]$", w) or w is sent[-1]:
            last_break = len(cur)
        if len(cur) > TEXT_MAX_W:
            if last_break > 0:
                out.append(cur[:last_break]); cur = cur[last_break:]
            else:
                cur = []
            last_break = -1
    if cur and (re.search(r"[.?!]$", cur[-1])):
        out.append(cur)
    return [c for c in out if len(c) >= 4]


def finish(words):
    """Text for a TTS prompt: ends with a full stop if the last clause ended on a comma."""
    t = " ".join(words)
    return re.sub(r"[,;:]$", ".", t)


def text_chunks(words, reserve_blocks, rng):
    """Whole sentences from reserve blocks, joined into 14-30-word chunks of varied length (never across a block
    edge), so a retry can pick a shorter or longer text."""
    chunks = []
    for bs, be in reserve_blocks:
        ws = [w["w"] for w in words if w["s"] >= bs and w["e"] <= be]
        sents, cur = [], []
        for w in ws:
            cur.append(w)
            if re.search(r"[.?!]$", w):
                sents += split_long(cur); cur = []
        acc, goal = [], rng.randint(TEXT_MIN_W, TEXT_MAX_W)
        for snt in sents:                     # a trailing unfinished sentence is dropped
            if len(acc) + len(snt) > TEXT_MAX_W:
                if len(acc) >= TEXT_MIN_W:
                    chunks.append(finish(acc))
                acc = [] if len(snt) > TEXT_MAX_W else list(snt)
                goal = rng.randint(TEXT_MIN_W, TEXT_MAX_W)
            else:
                acc += snt
            if len(acc) >= goal:
                chunks.append(finish(acc)); acc, goal = [], rng.randint(TEXT_MIN_W, TEXT_MAX_W)
    return chunks


def check_duplicates(cfg, work, n=8, limit=0.05):
    """Stop if two videos share transcript (same event re-uploaded by another channel): their copies would leak
    real-clip speech into prompts/texts. Compares 8-word phrases across every pair of videos."""
    grams = {}
    for s in cfg["speakers"]:
        for v in s["videos"]:
            ws = [norm_text(x["w"]) for x in jload(work / "asr" / f"{v['id']}.json")]
            grams[v["id"]] = {" ".join(ws[i:i + n]) for i in range(len(ws) - n)}
    bad = []
    ids = list(grams)
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            share = len(grams[a] & grams[b]) / max(1, min(len(grams[a]), len(grams[b])))
            if share > limit:
                bad.append(f"{a} and {b} share {share:.0%} of their transcript")
    if bad:
        sys.exit("duplicate videos (same event?), keep only one of each pair:\n  " + "\n  ".join(bad))


def stage_plan(cfg, work, seed):
    for s in cfg["speakers"]:
        for v in s["videos"]:
            if not (work / "asr" / f"{v['id']}.json").exists():
                sys.exit(f"run 'analyze' first ({v['id']} missing)")
    check_duplicates(cfg, work)
    rng = random.Random(seed)
    plan = {"speakers": {}}
    seen_text = set()
    for s in cfg["speakers"]:
        P = {"gender": s.get("gender", "?"), "real": [], "prompts": [], "texts": [], "vc_src": []}
        for v in s["videos"]:
            vid = v["id"]
            words = jload(work / "asr" / f"{vid}.json")
            diar = jload(work / "diar" / f"{vid}.json")
            if words is None or diar is None:
                sys.exit(f"run 'analyze' first ({vid} missing)")
            tgt, tot, regions = target_regions(diar, v.get("diar_speaker"))
            share = tot[tgt] / sum(tot.values())
            print(f"{s['speaker']} {vid}: target={tgt} ({share:.0%} of speech, {len(tot)} speakers)")
            # reserve blocks (whole time spans, for text) and target-only regions split by block
            dur = sf.info(str(work / "audio" / f"{vid}.wav")).duration
            reserve_blocks = [(k * BLOCK_S, min(dur, (k + 1) * BLOCK_S)) for k in range(1, int(dur // BLOCK_S) + 1, 2)]
            parts = split_blocks(regions)
            for c in cut_at_words(parts["real"], words, REAL_MIN, REAL_MAX, rng):
                P["real"].append({**c, "video_id": vid})
            res_clips = cut_at_words(parts["reserve"], words, PROMPT_MIN, PROMPT_MAX, rng)
            for k, c in enumerate(res_clips):   # alternate reserve segments between prompts and VC sources
                (P["prompts"] if k % 2 == 0 else P["vc_src"]).append({**c, "video_id": vid})
            for t in text_chunks(words, reserve_blocks, rng):
                if norm_text(t) not in seen_text:
                    seen_text.add(norm_text(t)); P["texts"].append({"text": t, "video_id": vid})
        P["vc_src"] = [c for c in P["vc_src"] if REAL_MIN <= c["e"] - c["s"] <= REAL_MAX]
        for k in ("real", "prompts", "texts", "vc_src"):
            rng.shuffle(P[k])
        plan["speakers"][s["speaker"]] = P
        print(f"  -> {len(P['real'])} real candidates, {len(P['prompts'])} prompts, {len(P['texts'])} texts, "
              f"{len(P['vc_src'])} VC sources (needs >= {cfg['n_real_per_speaker']} reals, "
              f"~{cfg['n_fake_per_speaker']} texts + spares)")
    jsave(work / "plan.json", plan)


# ----------------------------------------------------------------------------- stage: reals
def seg(work, vid, s, e):
    """Read only [s, e] seconds of a downloaded video's 16 kHz audio."""
    return sf.read(str(work / "audio" / f"{vid}.wav"), start=int(s * SR), stop=int(e * SR), dtype="float32")[0]


def round_robin_by_video(items):
    by = {}
    for it in items:
        by.setdefault(it["video_id"], []).append(it)
    out, lists = [], list(by.values())
    while any(lists):
        for l in lists:
            if l:
                out.append(l.pop(0))
    return out


def stage_reals(cfg, work, out):
    plan = jload(work / "plan.json")
    rows = []
    for spk, P in plan["speakers"].items():
        kept = 0
        for c in round_robin_by_video(P["real"]):
            if kept >= cfg["n_real_per_speaker"]:
                break
            x = seg(work, c["video_id"], c["s"], c["e"])
            cid = opaque(f"real/{spk}/{c['video_id']}/{c['s']:.3f}")
            d = process(x, out / "real" / f"{cid}.wav", work / "tmp")
            if not REAL_MIN <= d <= REAL_MAX:
                (out / "real" / f"{cid}.wav").unlink(); continue
            rows.append({"clip_id": cid, "label": "real", "speaker": spk, "video_id": c["video_id"],
                         "generator": "", "duration": round(d, 3), "start": c["s"], "end": c["e"]})
            kept += 1
        print(f"{spk}: {kept} real clips" + ("" if kept >= cfg["n_real_per_speaker"] else "  (SHORT: add videos)"))
    jsave(work / "reals.json", rows)


# ----------------------------------------------------------------------------- fakes (pilot + full)
class Pools:
    """Hands out prompts (round-robin, reusable), texts and VC sources (each at most once, ever)."""

    def __init__(self, cfg, work, state):
        self.plan = jload(work / "plan.json")["speakers"]
        self.cfg, self.work, self.state = cfg, work, state
        state.setdefault("used_text", {}); state.setdefault("used_src", {}); state.setdefault("prompt_rr", {})
        self.prompts = {s: round_robin_by_video(P["prompts"]) for s, P in self.plan.items()}
        self.lock = threading.Lock()

    def prompt(self, spk):
        with self.lock:
            k = self.state["prompt_rr"].get(spk, 0); self.state["prompt_rr"][spk] = k + 1
        ps = self.prompts[spk]
        if not ps:
            sys.exit(f"{spk}: no prompts in plan")
        return k % len(ps)

    def text(self, spk, want=TEXT_START_W, exclude=()):
        """First unused text with a word count in want=(lo, hi); else the unused one closest to that range."""
        lo, hi = want
        with self.lock:
            used = set(self.state["used_text"].get(spk, [])) | set(exclude)
            free = [i for i in range(len(self.plan[spk]["texts"])) if i not in used]
            if not free:
                return None
            n = lambda i: len(self.plan[spk]["texts"][i]["text"].split())
            pick = next((i for i in free if lo <= n(i) <= hi), None)
            if pick is None:
                pick = min(free, key=lambda i: max(lo - n(i), n(i) - hi))
            self.state["used_text"].setdefault(spk, []).append(pick)
            return pick

    def release(self, slot):
        """Give back the content of an attempt that failed or never ran: it was never in a clip."""
        c = slot.get("content", {})
        with self.lock:
            if "text_idx" in c:
                l = self.state["used_text"].get(slot["speaker"], [])
                if c["text_idx"] in l:
                    l.remove(c["text_idx"])
            elif "src_idx" in c:
                l = self.state["used_src"].get(c["src_spk"], [])
                if c["src_idx"] in l:
                    l.remove(c["src_idx"])
        slot.pop("content", None)

    def vc_source(self, spk, exclude=()):
        """Reserve speech of another speaker in the set (same gender if possible); each used once."""
        g = self.plan[spk]["gender"]
        others = sorted(self.plan, key=lambda o: (self.plan[o]["gender"] != g, o))
        with self.lock:
            for o in others:
                if o == spk:
                    continue
                used = set(self.state["used_src"].get(o, [])) | {i for oo, i in exclude if oo == o}
                for i in range(len(self.plan[o]["vc_src"])):
                    if i not in used:
                        self.state["used_src"].setdefault(o, []).append(i); return o, i
        return None


def prompt_wav(work, pools, spk, idx, joined=False):
    """16 kHz mono prompt file; joined=True -> >= 30 s (several prompts) for MetaVoice."""
    ps = pools.prompts[spk]
    p = work / "prompts" / spk / (f"{idx:04d}_joined.wav" if joined else f"{idx:04d}.wav")
    if not p.exists():
        segs, k, total = [], idx, 0.0
        while True:
            c = ps[k % len(ps)]
            segs.append(seg(work, c["video_id"], c["s"], c["e"]))
            total += c["e"] - c["s"]; k += 1
            if not joined or total >= 32 or k - idx >= len(ps):
                break
        p.parent.mkdir(parents=True, exist_ok=True)
        sf.write(p, np.concatenate(segs), SR, subtype="PCM_16")
    return str(p), ps[idx % len(ps)]["text"]


def source_wav(work, pools, o, i):
    c = pools.plan[o]["vc_src"][i]
    p = work / "vc_src" / o / f"{i:04d}.wav"
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        sf.write(p, seg(work, c["video_id"], c["s"], c["e"]), SR, subtype="PCM_16")
    return str(p), c["text"]


def new_attempt(slot, pools, work, fresh_text):
    spk, g = slot["speaker"], slot["generator"]
    if fresh_text or "content" not in slot:
        old = slot.get("content")
        if old:                                    # failed attempt: its text/source never reached the dataset
            slot.setdefault("tried", []).append([old.get("src_spk"), old.get("src_idx", old.get("text_idx"))])
            pools.release(slot)
        tried = slot.get("tried", [])
        if g in G.VC:
            r = pools.vc_source(spk, exclude=[(o, i) for o, i in tried])
            if r is None:
                return False
            slot["content"] = {"src_spk": r[0], "src_idx": r[1]}
        else:
            t = pools.text(spk, tuple(slot.get("want", TEXT_START_W)), exclude=[i for _, i in tried])
            if t is None:
                return False
            slot["content"] = {"text_idx": t}
        slot["prompt_idx"] = pools.prompt(spk); slot["seed_try"] = 0
    else:
        slot["seed_try"] += 1
    slot["attempt"] = slot.get("attempt", -1) + 1
    return True


def make_job(slot, pools, work, raw_dir):
    spk, g = slot["speaker"], slot["generator"]
    pw, ptext = prompt_wav(work, pools, spk, slot["prompt_idx"], joined=(g == "metavoice"))
    seed = 1234 + 1000 * slot["seed_try"] + slot["attempt"]
    jid = f"{slot['id']}_a{slot['attempt']}"
    job = {"job_id": jid, "prompt_wav": pw, "prompt_text": ptext, "seed": seed,
           "out_path": str(raw_dir / g / f"{jid}.wav")}
    if g in G.VC:
        sw, stext = source_wav(work, pools, slot["content"]["src_spk"], slot["content"]["src_idx"])
        job["source_wav"] = sw; slot["ref_text"] = stext
    else:
        t = pools.plan[spk]["texts"][slot["content"]["text_idx"]]["text"]
        job["text"] = t; slot["ref_text"] = t
    slot["video_id"] = pools.prompts[spk][slot["prompt_idx"] % len(pools.prompts[spk])]["video_id"]
    return job


def run_slots(slots, pools, cfg, work, final_dir, state_path, state, gpus):
    raw_dir = work / "gen_raw"
    broken = set()
    for r in range(MAX_ROUNDS):
        todo = [s for s in slots if s["status"] in ("new", "retry") and s["generator"] not in broken]
        if not todo:
            break
        jobs_by_gen = {}
        for s in todo:
            fresh = s["status"] == "new" or s.get("seed_try", 0) + 1 >= MAX_SEED_TRIES
            if not new_attempt(s, pools, work, fresh):
                s["status"] = "failed"; s["why"] = "pool exhausted"; continue
            jobs_by_gen.setdefault(s["generator"], []).append((s, make_job(s, pools, work, raw_dir)))
        jsave(state_path, state)
        print(f"round {r + 1}: {sum(len(v) for v in jobs_by_gen.values())} clips over {len(jobs_by_gen)} generators")

        gpu_q = list(gpus); lock = threading.Lock(); n_ok = {}

        def one(g):
            with lock:
                gpu = gpu_q.pop(0)
            try:
                pairs = jobs_by_gen[g]
                ok, bad, log = G.run_generator(g, [j for _, j in pairs], gpu, work / "gen_raw", "speaker")
                n_ok[g] = ok
                print(f"  {g}: {ok} ok, {bad} failed{f' ({log})' if bad else ''}", flush=True)
            finally:
                with lock:
                    gpu_q.append(gpu)

        with ThreadPoolExecutor(len(gpus)) as ex:
            list(ex.map(one, jobs_by_gen))
        for g, pairs in list(jobs_by_gen.items()):
            if n_ok.get(g, 0) == 0 and len(pairs) >= 3:   # nothing at all came out: the generator is broken
                broken.add(g)
                log = work / "gen_raw" / "_jobs" / f"{g}.log"
                print(f"  {g}: produced nothing, stopping it (texts given back). See {log}")
                for s, _ in pairs:
                    pools.release(s)   # keep attempt: a rerun needs new job ids or the runner skips them
                    s["status"] = "failed"; s["why"] = "generator broken"
                del jobs_by_gen[g]

        import jiwer
        for g, pairs in jobs_by_gen.items():
            for s, j in pairs:
                raw = Path(j["out_path"])
                if not raw.exists():
                    s["status"] = "retry"; s["why"] = "generator error"; continue
                cid = opaque(f"fake/{s['id']}")
                dst = final_dir / f"{cid}.wav"
                d = process(ffmpeg_decode(raw), dst, work / "tmp")
                if not REAL_MIN <= d <= REAL_MAX:
                    dst.unlink(); s["status"] = "retry"; s["why"] = f"duration {d:.1f}s"
                    if not 0.85 * REAL_MIN <= d <= 1.15 * REAL_MAX:     # far off: a new seed will not fix it
                        s["seed_try"] = MAX_SEED_TRIES
                    if g not in G.VC:                                    # next text sized for this generator's pace
                        n = len(s["ref_text"].split())
                        aim = n * (8.0 / d)                              # words that would give ~8 s
                        s["want"] = [max(6, int(aim) - 3), int(aim) + 3]
                    continue
                hyp = transcribe(dst, words=False)
                w = jiwer.wer(norm_text(s["ref_text"]) or "x", norm_text(hyp) or "x")
                if w > WER_MAX:
                    dst.unlink(); s["status"] = "retry"; s["why"] = f"WER {w:.2f}"; continue
                s.update(status="done", clip_id=cid, duration=round(d, 3), wer=round(w, 3), why="")
        jsave(state_path, state)
    for s in slots:
        if s["status"] == "retry":
            s["status"] = "failed"
    jsave(state_path, state)
    by = {}
    for s in slots:
        by.setdefault(s["generator"], {}).setdefault(s["status"], 0); by[s["generator"]][s["status"]] += 1
    for g, c in by.items():
        print(f"  {g:11s} {c}")


def all_gens(cfg):
    return [g for g in cfg["generators"] if g != "rvc"]           # RVC is not zero-shot: excluded by the plan


def stage_fakes(cfg, work, out, gpus, pilot, only=None):
    state_path = work / ("pilot_state.json" if pilot else "fake_state.json")
    state = jload(state_path, {})
    # 'used' = texts/sources held by a finished or still-pending slot of the pilot or the full run. A failed
    # attempt's text never reached the dataset, so it is free again (old runs threw those away).
    shared = jload(work / "fake_state.json", {}) if pilot else jload(work / "pilot_state.json", {})
    ut, us = {}, {}
    for s_ in state.get("slots", []) + shared.get("slots", []):
        c = s_.get("content")
        if not c or s_["status"] == "failed":
            continue
        if "text_idx" in c:
            ut.setdefault(s_["speaker"], set()).add(c["text_idx"])
        elif "src_idx" in c:
            us.setdefault(c["src_spk"], set()).add(c["src_idx"])
    if "slots" in state or "slots" in shared:
        state["used_text"] = {k: sorted(v) for k, v in ut.items()}
        state["used_src"] = {k: sorted(v) for k, v in us.items()}
    pools = Pools(cfg, work, state)
    gens = all_gens(cfg)          # slots for every generator, so the spread does not depend on what is installed now
    spks = list(pools.plan)
    if "slots" not in state:
        slots = []
        if pilot:
            for g in gens:
                for k in range(3):
                    slots.append({"id": f"pilot_{g}_{k}", "speaker": spks[k % len(spks)], "generator": g, "status": "new"})
        else:
            n = cfg["n_fake_per_speaker"]
            for spk in spks:
                for k in range(n):                       # even spread: generator k % len(gens)
                    g = gens[k % len(gens)]
                    slots.append({"id": f"{spk}_{g}_{k:05d}", "speaker": spk, "generator": g, "status": "new"})
        state["slots"] = slots
    run = [s for s in state["slots"] if only is None or s["generator"] in only]
    miss = sorted({s["generator"] for s in run} - {g for g in gens if (G.GENS / g / ".venv" / "bin" / "python").exists()})
    if miss:
        print(f"not installed, their slots wait: {', '.join(miss)}")
        run = [s for s in run if s["generator"] not in miss]
    for s in run:                                     # a generator that was redone (reinstalled) retries its failures
        if s["status"] == "failed":
            s["status"] = "retry"
    run_slots(run, pools, cfg, work, out / ("pilot" if pilot else "fake"), state_path, state, gpus)
    left = [s for s in run if s["status"] != "done"]
    if left:
        print(f"{len(left)} slot(s) not done: " + ", ".join(f"{s['id']} ({s.get('why', '')})" for s in left[:10]))
    if pilot:
        print(f"\nlisten to {out / 'pilot'}  (index: {work / 'pilot_state.json'})")
        for s in run:
            print(f"  {s['generator']:11s} {s['speaker']} {s['status']:6s} {s.get('clip_id', ''):12s} "
                  f"{s.get('duration', '')!s:6s} wer={s.get('wer', '')} {s.get('why', '')}")


def stage_reset(work, out, only):
    """Throw away a generator's clips (pilot + fakes) so it is made again; used texts stay used (never reused)."""
    if not only:
        sys.exit("reset needs --gen")
    for name, sub in (("pilot_state.json", "pilot"), ("fake_state.json", "fake")):
        st = jload(work / name, {})
        n = 0
        for s in st.get("slots", []):
            if s["generator"] in only:
                if s.get("clip_id"):
                    (out / sub / f"{s['clip_id']}.wav").unlink(missing_ok=True)
                for k in ("clip_id", "duration", "wer", "why", "content", "attempt", "seed_try"):
                    s.pop(k, None)
                s["status"] = "new"; n += 1
        if st:
            jsave(work / name, st)
        print(f"{sub}: {n} slot(s) reset for {', '.join(only)}")


# ----------------------------------------------------------------------------- stage: metadata
def stage_metadata(work, out):
    rows = [{k: r[k] for k in ("clip_id", "label", "speaker", "video_id", "generator", "duration")}
            for r in jload(work / "reals.json", [])]
    for s in jload(work / "fake_state.json", {}).get("slots", []):
        if s["status"] == "done":
            rows.append({"clip_id": s["clip_id"], "label": "fake", "speaker": s["speaker"],
                         "video_id": s["video_id"], "generator": s["generator"], "duration": s["duration"]})
    with open(out / "metadata.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["clip_id", "label", "speaker", "video_id", "generator", "duration"])
        w.writeheader(); w.writerows(rows)
    n = {}
    for r in rows:
        n[(r["label"], r["speaker"])] = n.get((r["label"], r["speaker"]), 0) + 1
    print(f"{out / 'metadata.csv'}: {len(rows)} rows  " + "  ".join(f"{l}/{s}={c}" for (l, s), c in sorted(n.items())))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["download", "analyze", "plan", "reals", "pilot", "fakes", "reset", "metadata"])
    ap.add_argument("--config", default=str(HERE / "speakers.json"))
    ap.add_argument("--work", default=str(HERE / "work"))
    ap.add_argument("--out", default=str(HERE / "out"))
    ap.add_argument("--gpus", default="0", help="comma list; generators run in parallel, one per GPU")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gen", help="pilot/fakes: only these generators (comma list)")
    a = ap.parse_args()
    cfg, work, out = load_cfg(a.config), Path(a.work), Path(a.out)
    gpus = a.gpus.split(",")
    if a.stage == "download":
        stage_download(cfg, work)
    elif a.stage == "analyze":
        stage_analyze(cfg, work)
    elif a.stage == "plan":
        stage_plan(cfg, work, a.seed)
    elif a.stage == "reals":
        stage_reals(cfg, work, out)
    elif a.stage in ("pilot", "fakes"):
        stage_fakes(cfg, work, out, gpus, pilot=a.stage == "pilot", only=a.gen.split(",") if a.gen else None)
    elif a.stage == "reset":
        stage_reset(work, out, a.gen.split(",") if a.gen else None)
    else:
        stage_metadata(work, out)


if __name__ == "__main__":
    main()
