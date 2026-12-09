"""Zonos v0.1 transformer (AR). README usage: speaker embedding from the prompt, make_cond_dict defaults
(en-us, fmax 22050 for cloning, pitch_std 20, speaking_rate 15), cfg_scale 2, default sampling."""
from pathlib import Path
import os
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")  # torch.compile -> no-op (no Python headers for triton)

D = Path(__file__).resolve().parent


class Generator:
    def __init__(self, device):
        import torch
        from zonos.model import Zonos

        ck = D / "ckpt" / "Zonos-v0.1-transformer"
        self.torch, self.device = torch, device
        self.model = Zonos.from_local(str(ck / "config.json"), str(ck / "model.safetensors"), device=device)
        self.model.requires_grad_(False).eval()

    def generate(self, text, prompt_wav, prompt_text, out_path, seed):
        import torchaudio
        from zonos.conditioning import make_cond_dict

        wav, sr = torchaudio.load(prompt_wav)
        spk = self.model.make_speaker_embedding(wav, sr)
        cond = make_cond_dict(text=text, speaker=spk, language="en-us")
        import inspect
        kw = {"progress_bar": False}
        if "disable_torch_compile" in inspect.signature(self.model.generate).parameters:
            kw["disable_torch_compile"] = True  # no python3.12-devel on this host -> triton can't build
        codes = self.model.generate(self.model.prepare_conditioning(cond), **kw)
        out = self.model.autoencoder.decode(codes).cpu()
        torchaudio.save(out_path, out[0], self.model.autoencoder.sampling_rate)
