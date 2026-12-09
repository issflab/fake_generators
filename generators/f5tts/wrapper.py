"""F5-TTS v1 Base (flow matching, NAR). Official API defaults: Euler ODE, 32 NFE steps, CFG 2, sway -1."""
from pathlib import Path

D = Path(__file__).resolve().parent


class Generator:
    def __init__(self, device):
        from f5_tts.api import F5TTS

        ck = D / "ckpt" / "F5TTS_v1_Base"
        self.tts = F5TTS(model="F5TTS_v1_Base", ckpt_file=str(next(ck.glob("model_*.safetensors"))),
                         vocab_file=str(ck / "vocab.txt"), vocoder_local_path=str(D / "ckpt" / "vocos-mel-24khz"),
                         device=device)

    def generate(self, text, prompt_wav, prompt_text, out_path, seed):
        self.tts.infer(ref_file=prompt_wav, ref_text=prompt_text, gen_text=text, nfe_step=32, cfg_strength=2,
                       file_wave=out_path, seed=seed, show_info=lambda *a, **k: None, progress=None)
