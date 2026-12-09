"""VoxCPM2 (tokenizer-free diffusion-AR TTS). README "ultimate cloning": prompt audio + its transcript,
with the same clip as reference audio; README defaults cfg_value 2.0, inference_timesteps 10; no denoiser."""
from pathlib import Path

D = Path(__file__).resolve().parent


class Generator:
    def __init__(self, device):
        from voxcpm import VoxCPM

        self.model = VoxCPM.from_pretrained(str(D / "ckpt" / "VoxCPM2"), load_denoiser=False,
                                            local_files_only=True, device=device)

    def generate(self, text, prompt_wav, prompt_text, out_path, seed):
        import soundfile as sf

        wav = self.model.generate(text=text, prompt_wav_path=prompt_wav, prompt_text=prompt_text,
                                  reference_wav_path=prompt_wav, cfg_value=2.0, inference_timesteps=10, seed=seed)
        sf.write(out_path, wav, self.model.tts_model.sample_rate)
