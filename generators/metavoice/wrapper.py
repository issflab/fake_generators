"""MetaVoice-1B v0.1 (AR causal GPT over EnCodec tokens + non-causal second stage + MBD + DeepFilterNet).
fam.llm.fast_inference.TTS (the README's recommended path), defaults top_p 0.95, guidance_scale 3.0,
temperature 1.0, no quantisation. MetaVoice requires >= 30 s of speaker reference, so the job builder gives it
3-4 prompts of one video concatenated (prompt_wav is that file; all prompt ids are recorded)."""
import os
import shutil
from pathlib import Path

D = Path(__file__).resolve().parent


class Generator:
    def __init__(self, device):
        os.chdir(D / "repo")
        from fam.llm.fast_inference import TTS

        self.tts = TTS(model_name="metavoiceio/metavoice-1B-v0.1", output_dir=str(D / "outputs"))

    def generate(self, text, prompt_wav, prompt_text, out_path, seed):
        self.tts._seed = seed
        wav = self.tts.synthesise(text=text, spk_ref_path=prompt_wav, top_p=0.95, guidance_scale=3.0, temperature=1.0)
        shutil.move(wav, out_path)
