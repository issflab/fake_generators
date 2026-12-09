"""SSR-Speech English (AR, VoiceCraft-style Encodec-token LM), TTS MODE ONLY, NO WATERMARK.
Follows inference_v2.py --tts with the README's English TTS flags (--aug_text, --cfg_stride 5; defaults
cfg_coef 1.5, top_p 0.8, top_k 0, temperature 1, stop_repetition 2, kvcache 1, 16 kHz / 50 Hz codec).
--use_watermark is NOT passed, so decoding uses the plain Encodec decode (no watermark embedding).
Differences from the demo script: the prompt transcript comes from our Whisper large-v3 (the demo uses
WhisperX), and prompts are already short (3-6 s), so the demo's cut-to-3-s step is not needed. As in the
script: lower-cased text, digits spelled out (num2words), target = prompt transcript + ' ' + text,
mask at the end of the prompt, and only the generated part is returned (cut at the mask)."""
import os
import re
import sys
from argparse import Namespace
from pathlib import Path

D = Path(__file__).resolve().parent


def numbers_to_words(s):
    from num2words import num2words
    s = re.sub(r"(\d+)", r" \1 ", s)
    return re.sub(r"\s+", " ", re.sub(r"\b\d+\b", lambda m: num2words(m.group(0)), s)).strip()


class Generator:
    def __init__(self, device):
        # Import the installed audiocraft package BEFORE the repo root goes on sys.path: otherwise the repo's outer
        # audiocraft/ folder is taken as an empty namespace package, the real package __init__ (which imports
        # data, modules, models in a safe order) never runs, and audiocraft.solvers hits a circular import.
        import audiocraft  # noqa: F401
        os.chdir(D / "repo"); sys.path.insert(0, str(D / "repo"))
        import torch
        from data.tokenizer import AudioTokenizer, TextTokenizer
        from models import ssr

        self.torch, self.device = torch, device
        ck = D / "ckpt" / "SSR-Speech-English"
        c = torch.load(ck / "English.pth", map_location="cpu")
        self.model = ssr.SSR_Speech(c["config"]); self.model.load_state_dict(c["model"])
        self.config = vars(self.model.args); self.phn2num = c["phn2num"]
        self.model.to(device).eval()
        self.audio_tok = AudioTokenizer(signature=str(ck / "wmencodec.th"))
        self.text_tok = TextTokenizer(backend="espeak")
        self.decode = {"top_k": 0, "top_p": 0.8, "temperature": 1, "stop_repetition": 2, "kvcache": 1,
                       "codec_audio_sr": 16000, "codec_sr": 50}

    def generate(self, text, prompt_wav, prompt_text, out_path, seed):
        import soundfile as sf
        import torchaudio
        from inference_scale import inference_one_sample

        torch = self.torch
        info = torchaudio.info(prompt_wav)
        dur = info.num_frames / info.sample_rate
        orig = numbers_to_words(prompt_text).lower()
        target = orig + " " + numbers_to_words(text).lower()
        mask = torch.LongTensor([[round(dur * 50), round(dur * 50)]])
        out = inference_one_sample(self.model, Namespace(**self.config), self.phn2num, self.text_tok, self.audio_tok,
                                   prompt_wav, orig, target, mask, 1.5, 5, True, False, False, True,
                                   self.device, self.decode)
        sf.write(out_path, out[0].squeeze(0).cpu().numpy(), 16000)
