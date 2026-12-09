"""Tortoise-TTS (AR + CLVP re-ranking + diffusion decoder + UnivNet... HiFi vocoder). tts_with_preset with
kv_cache and fp16 (official options). Preset from GEN_PRESET (default 'fast', the README's choice for mass
inference; 'ultra_fast' if the speed rule requires it). Voice = the prompt clip at 22.05 kHz."""
import os
from pathlib import Path

D = Path(__file__).resolve().parent
os.environ.setdefault("TORTOISE_MODELS_DIR", str(D / "models"))


class Generator:
    def __init__(self, device):
        from tortoise.api import TextToSpeech

        self.preset = os.environ.get("GEN_PRESET", "fast")
        self.tts = TextToSpeech(kv_cache=True, half=True, use_deepspeed=False, device=device,
                                models_dir=os.environ["TORTOISE_MODELS_DIR"])

    def generate(self, text, prompt_wav, prompt_text, out_path, seed):
        import soundfile as sf
        from tortoise.utils.audio import load_audio

        voice = [load_audio(prompt_wav, 22050)]
        gen = self.tts.tts_with_preset(text, preset=self.preset, voice_samples=voice, use_deterministic_seed=seed,
                                       verbose=False, k=1)
        sf.write(out_path, gen.squeeze().float().cpu().numpy(), 24000)
