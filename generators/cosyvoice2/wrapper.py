"""CosyVoice2-0.5B (Qwen2-based AR text-to-token LM + flow-matching decoder + HiFT vocoder).
example.py zero-shot usage: inference_zero_shot(text, prompt_text, prompt_wav), no JIT / TensorRT / vLLM,
fp32, non-streaming. Text segments returned by the frontend are concatenated."""
import sys
from pathlib import Path

D = Path(__file__).resolve().parent
sys.path[:0] = [str(D / "repo"), str(D / "repo" / "third_party" / "Matcha-TTS")]


class Generator:
    def __init__(self, device):
        import torch
        from cosyvoice.cli.cosyvoice import CosyVoice2

        assert device.startswith("cuda")
        torch.cuda.set_device(device)
        self.torch = torch
        self.tts = CosyVoice2(str(D / "ckpt" / "CosyVoice2-0.5B"), load_jit=False, load_trt=False, fp16=False)

    def generate(self, text, prompt_wav, prompt_text, out_path, seed):
        import soundfile as sf

        parts = [j["tts_speech"] for j in self.tts.inference_zero_shot(text, prompt_text, prompt_wav, stream=False)]
        wav = self.torch.cat(parts, dim=1).squeeze(0).cpu().numpy()
        sf.write(out_path, wav, self.tts.sample_rate)
