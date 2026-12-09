"""StyleTTS2, LibriTTS multi-speaker checkpoint (epochs_2nd_00020), zero-shot via style encoders on the prompt.
Code follows Demo/Inference_LibriTTS.ipynb ("Synthesize speech"): espeak en-us phonemes, ADPM2 sampler with
Karras schedule, alpha 0.3, beta 0.7, diffusion_steps 5, embedding_scale 1, last 50 samples dropped."""
import os
import sys
from pathlib import Path

D = Path(__file__).resolve().parent
os.environ.setdefault("NLTK_DATA", str(D / "nltk_data"))


class Generator:
    def __init__(self, device):
        os.chdir(D / "repo"); sys.path.insert(0, str(D / "repo"))
        import nltk
        import phonemizer
        import torch
        import torchaudio
        import yaml
        from models import build_model, load_ASR_models, load_F0_models
        from Modules.diffusion.sampler import ADPM2Sampler, DiffusionSampler, KarrasSchedule
        from text_utils import TextCleaner
        from utils import recursive_munch
        from Utils.PLBERT.util import load_plbert

        for pkg in ("punkt", "punkt_tab"):
            try:
                nltk.data.find(f"tokenizers/{pkg}")
            except LookupError:
                nltk.download(pkg, download_dir=os.environ["NLTK_DATA"], quiet=True)
        self.torch, self.device = torch, device
        self.cleaner = TextCleaner()
        self.phon = phonemizer.backend.EspeakBackend(language="en-us", preserve_punctuation=True, with_stress=True)
        self.to_mel = torchaudio.transforms.MelSpectrogram(n_mels=80, n_fft=2048, win_length=1200, hop_length=300)
        ck = D / "ckpt" / "StyleTTS2-LibriTTS" / "Models" / "LibriTTS"
        config = yaml.safe_load(open(ck / "config.yml"))
        text_aligner = load_ASR_models(config["ASR_path"], config["ASR_config"])
        pitch = load_F0_models(config["F0_path"])
        plbert = load_plbert(config["PLBERT_dir"])
        self.params = recursive_munch(config["model_params"])
        model = build_model(self.params, text_aligner, pitch, plbert)
        state = torch.load(ck / "epochs_2nd_00020.pth", map_location="cpu")["net"]
        for k in model:
            if k in state:
                try:
                    model[k].load_state_dict(state[k])
                except Exception:
                    model[k].load_state_dict({n[7:]: v for n, v in state[k].items()}, strict=False)
        for k in model:
            model[k].eval().to(device)
        self.model = model
        self.sampler = DiffusionSampler(model.diffusion.diffusion, sampler=ADPM2Sampler(),
                                        sigma_schedule=KarrasSchedule(sigma_min=0.0001, sigma_max=3.0, rho=9.0), clamp=False)

    def _style(self, path):
        import librosa
        torch = self.torch
        wave, _ = librosa.load(path, sr=24000)
        audio, _ = librosa.effects.trim(wave, top_db=30)
        mel = self.to_mel(torch.from_numpy(audio).float())
        mel = ((torch.log(1e-5 + mel.unsqueeze(0)) + 4) / 4).to(self.device)
        with torch.no_grad():
            return torch.cat([self.model.style_encoder(mel.unsqueeze(1)), self.model.predictor_encoder(mel.unsqueeze(1))], dim=1)

    def generate(self, text, prompt_wav, prompt_text, out_path, seed, alpha=0.3, beta=0.7, diffusion_steps=5, embedding_scale=1):
        import soundfile as sf
        from nltk.tokenize import word_tokenize
        torch, dev, m = self.torch, self.device, self.model
        ref_s = self._style(prompt_wav)
        ps = " ".join(word_tokenize(self.phon.phonemize([text.strip()])[0]))
        tokens = self.cleaner(ps); tokens.insert(0, 0)
        tokens = torch.LongTensor(tokens).to(dev).unsqueeze(0)
        with torch.no_grad():
            lens = torch.LongTensor([tokens.shape[-1]]).to(dev)
            mask = torch.gt(torch.arange(lens.max()).unsqueeze(0).expand(1, -1).type_as(lens) + 1, lens.unsqueeze(1)).to(dev)
            t_en = m.text_encoder(tokens, lens, mask)
            bert_dur = m.bert(tokens, attention_mask=(~mask).int())
            d_en = m.bert_encoder(bert_dur).transpose(-1, -2)
            s_pred = self.sampler(noise=torch.randn((1, 256)).unsqueeze(1).to(dev), embedding=bert_dur,
                                  embedding_scale=embedding_scale, features=ref_s, num_steps=diffusion_steps).squeeze(1)
            s, ref = s_pred[:, 128:], s_pred[:, :128]
            ref = alpha * ref + (1 - alpha) * ref_s[:, :128]
            s = beta * s + (1 - beta) * ref_s[:, 128:]
            d = m.predictor.text_encoder(d_en, s, lens, mask)
            x, _ = m.predictor.lstm(d)
            dur = torch.round(torch.sigmoid(m.predictor.duration_proj(x)).sum(axis=-1).squeeze()).clamp(min=1)
            aln = torch.zeros(lens, int(dur.sum().data)); c = 0
            for i in range(aln.size(0)):
                aln[i, c:c + int(dur[i].data)] = 1; c += int(dur[i].data)
            en = d.transpose(-1, -2) @ aln.unsqueeze(0).to(dev)
            if self.params.decoder.type == "hifigan":
                en = torch.cat([en[:, :, :1], en[:, :, :-1]], dim=2)
            F0, N = m.predictor.F0Ntrain(en, s)
            asr = t_en @ aln.unsqueeze(0).to(dev)
            if self.params.decoder.type == "hifigan":
                asr = torch.cat([asr[:, :, :1], asr[:, :, :-1]], dim=2)
            out = m.decoder(asr, F0, N, ref.squeeze().unsqueeze(0))
        sf.write(out_path, out.squeeze().cpu().numpy()[..., :-50], 24000)
