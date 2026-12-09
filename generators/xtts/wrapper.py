"""XTTS-v2 (Coqui TTS 0.22.0, AR GPT-2 + HiFi-GAN decoder). Documented manual-inference path; sampling
parameters from the checkpoint's config.json (temperature, length/repetition penalty, top_k, top_p)."""
from pathlib import Path

D = Path(__file__).resolve().parent


class Generator:
    def __init__(self, device):
        import torch
        from TTS.tts.configs.xtts_config import XttsConfig
        from TTS.tts.models.xtts import Xtts

        ck = D / "ckpt" / "XTTS-v2"
        self.cfg = XttsConfig(); self.cfg.load_json(str(ck / "config.json"))
        self.model = Xtts.init_from_config(self.cfg)
        self.model.load_checkpoint(self.cfg, checkpoint_dir=str(ck), eval=True)
        self.model.to(device)
        self.torch = torch

    def generate(self, text, prompt_wav, prompt_text, out_path, seed):
        import soundfile as sf

        c = self.cfg
        lat, spk = self.model.get_conditioning_latents(audio_path=[prompt_wav], gpt_cond_len=c.gpt_cond_len,
                                                       gpt_cond_chunk_len=c.gpt_cond_chunk_len, max_ref_length=c.max_ref_len)
        out = self.model.inference(text, "en", lat, spk, temperature=c.temperature, length_penalty=c.length_penalty,
                                   repetition_penalty=c.repetition_penalty, top_k=c.top_k, top_p=c.top_p)
        sf.write(out_path, out["wav"], 24000)
