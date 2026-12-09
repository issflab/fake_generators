"""MaskGCT (Amphion; NAR masked generative T2S + S2A over w2v-BERT 2.0 semantic and DAC-style acoustic codes).
Mirrors models/tts/maskgct/maskgct_inference.py with local checkpoint files; maskgct_inference defaults
(target_len estimated from the prompt's speaking rate, 25 T2S steps, cfg 2.5, rescale 0.75,
S2A steps [25,10,1,...], cfg 2.5)."""
import os
import sys
from pathlib import Path

D = Path(__file__).resolve().parent


class Generator:
    def __init__(self, device):
        os.chdir(D / "repo"); sys.path.insert(0, str(D / "repo"))
        import safetensors.torch
        import torch
        from models.tts.maskgct import maskgct_utils as U

        dev = torch.device(device)
        cfg = U.load_config("./models/tts/maskgct/config/maskgct.json")
        sem, mean, std = U.build_semantic_model(dev)
        sem_codec = U.build_semantic_codec(cfg.model.semantic_codec, dev)
        enc, dec = U.build_acoustic_codec(cfg.model.acoustic_codec, dev)
        t2s = U.build_t2s_model(cfg.model.t2s_model, dev)
        s2a1 = U.build_s2a_model(cfg.model.s2a_model.s2a_1layer, dev)
        s2af = U.build_s2a_model(cfg.model.s2a_model.s2a_full, dev)
        ck = D / "ckpt" / "MaskGCT"
        for m, f in [(sem_codec, "semantic_codec/model.safetensors"), (enc, "acoustic_codec/model.safetensors"),
                     (dec, "acoustic_codec/model_1.safetensors"), (t2s, "t2s_model/model.safetensors"),
                     (s2a1, "s2a_model/s2a_model_1layer/model.safetensors"), (s2af, "s2a_model/s2a_model_full/model.safetensors")]:
            safetensors.torch.load_model(m, str(ck / f))
        self.pipe = U.MaskGCT_Inference_Pipeline(sem, sem_codec, enc, dec, t2s, s2a1, s2af, mean, std, dev)

    def generate(self, text, prompt_wav, prompt_text, out_path, seed):
        import soundfile as sf

        audio = self.pipe.maskgct_inference(prompt_wav, prompt_text, text, "en", "en", target_len=None)
        sf.write(out_path, audio, 24000)
