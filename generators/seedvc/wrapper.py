"""Seed-VC v1 (zero-shot VC: Whisper-small content + DiT flow matching + BigVGAN, 22.05 kHz, no F0 condition).
Runs the official inference.py main() per clip with its CLI defaults (diffusion_steps 30, length_adjust 1.0,
inference_cfg_rate 0.7, fp16 True); models are loaded once and reused. Source = LibriTTS-R utterance,
target = the target-speaker prompt."""
import os
import shutil
import sys
import tempfile
from argparse import Namespace
from pathlib import Path

D = Path(__file__).resolve().parent


class Generator:
    def __init__(self, device):
        os.chdir(D / "repo"); sys.path.insert(0, str(D / "repo"))
        import torch
        torch.cuda.set_device(device)
        import inference as I

        self.I = I
        self.args = Namespace(source=None, target=None, output=None, diffusion_steps=30, length_adjust=1.0,
                              inference_cfg_rate=0.7, f0_condition=False, auto_f0_adjust=False, semi_tone_shift=0,
                              checkpoint=None, config=None, fp16=True)
        models = I.load_models(self.args)
        I.load_models = lambda args: models

    def generate(self, source_wav, prompt_wav, prompt_text, out_path, seed):
        a = Namespace(**vars(self.args))
        with tempfile.TemporaryDirectory() as td:
            a.source, a.target, a.output = source_wav, prompt_wav, td
            self.I.main(a)
            outs = list(Path(td).glob("*.wav"))
            if len(outs) != 1:
                raise RuntimeError(f"expected one output, got {outs}")
            shutil.move(str(outs[0]), out_path)
