"""IndexTTS-2 (AR GPT + flow-matching s2mel + BigVGAN). Speaker prompt only (emotion taken from the same
prompt, the default), fp16 (official option), default sampling kwargs; QwenEmotion text model not loaded
(only needed for emotion-from-text, which is not used)."""
import os
from pathlib import Path

D = Path(__file__).resolve().parent


class Generator:
    def __init__(self, device):
        os.chdir(D / "repo")
        from indextts.infer_v2 import IndexTTS2

        ck = D / "ckpt" / "IndexTTS-2"
        self.tts = IndexTTS2(cfg_path=str(ck / "config.yaml"), model_dir=str(ck), use_fp16=True, device=device,
                             use_cuda_kernel=False, use_deepspeed=False, use_qwen_emo=False)

    def generate(self, text, prompt_wav, prompt_text, out_path, seed):
        self.tts.infer(spk_audio_prompt=prompt_wav, text=text, output_path=out_path, verbose=False)
