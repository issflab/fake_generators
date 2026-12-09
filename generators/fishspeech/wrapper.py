"""Fish-Speech v1.5.1 (dual-AR, firefly-gan VQ decoder). Same path as the official API server
(tools/server/model_manager.py): LLaMA queue + decoder + TTSInferenceEngine, bf16, no compile.
Reference = prompt audio + transcript; API defaults top_p 0.7, repetition_penalty 1.2, temperature 0.7,
chunk_length 200, normalize on."""
import os
import sys
from pathlib import Path

D = Path(__file__).resolve().parent


class Generator:
    def __init__(self, device):
        os.chdir(D / "repo"); sys.path.insert(0, str(D / "repo"))
        import torch
        from fish_speech.inference_engine import TTSInferenceEngine
        from fish_speech.models.text2semantic.inference import launch_thread_safe_queue
        from fish_speech.models.vqgan.inference import load_model as load_decoder_model

        ck = D / "ckpt" / "fish-speech-1.5"
        q = launch_thread_safe_queue(checkpoint_path=str(ck), device=device, precision=torch.bfloat16, compile=False)
        dec = load_decoder_model(config_name="firefly_gan_vq",
                                 checkpoint_path=str(ck / "firefly-gan-vq-fsq-8x1024-21hz-generator.pth"), device=device)
        self.engine = TTSInferenceEngine(llama_queue=q, decoder_model=dec, precision=torch.bfloat16, compile=False)

    def generate(self, text, prompt_wav, prompt_text, out_path, seed):
        import soundfile as sf
        from fish_speech.utils.schema import ServeReferenceAudio, ServeTTSRequest

        req = ServeTTSRequest(text=text, references=[ServeReferenceAudio(audio=Path(prompt_wav).read_bytes(), text=prompt_text)],
                              seed=seed, max_new_tokens=1024, chunk_length=200, top_p=0.7,
                              repetition_penalty=1.2, temperature=0.7, format="wav")
        for r in self.engine.inference(req):
            if r.code == "error":
                raise RuntimeError(str(r.error))
            if r.code == "final":
                sr, audio = r.audio
                sf.write(out_path, audio, sr)
                return
        raise RuntimeError("no final audio")
