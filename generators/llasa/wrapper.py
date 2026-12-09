"""LLASA-1B (Llama codec LM over X-codec2 tokens). Prompted-TTS code from the Llasa-1B model card:
prompt audio encoded to X-codec2 ids and given as the assistant prefix, prompt text + target text as input,
sampling do_sample, top_p 1, temperature 0.8, max_length 2048. Only the generated part is kept
(the prompt's re-synthesised samples are cut off, as in the card's commented line), so no prompt audio
is in the output."""
from pathlib import Path

D = Path(__file__).resolve().parent


class Generator:
    def __init__(self, device):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from xcodec2.modeling_xcodec2 import XCodec2Model

        self.torch, self.device = torch, device
        lm = D / "ckpt" / "Llasa-1B"
        self.tok = AutoTokenizer.from_pretrained(str(lm))
        self.model = AutoModelForCausalLM.from_pretrained(str(lm)).eval().to(device)
        self.codec = XCodec2Model.from_pretrained(str(D / "ckpt" / "xcodec2")).eval().to(device)
        self.end_id = self.tok.convert_tokens_to_ids("<|SPEECH_GENERATION_END|>")

    def generate(self, text, prompt_wav, prompt_text, out_path, seed):
        import soundfile as sf

        torch = self.torch
        x, sr = sf.read(prompt_wav, dtype="float32")
        assert sr == 16000, "X-codec2 supports 16 kHz only"
        x = torch.from_numpy(x).float().unsqueeze(0)
        with torch.no_grad():
            codes = self.codec.encode_code(input_waveform=x)[0, 0, :]
            prefix = [f"<|s_{int(i)}|>" for i in codes]
            chat = [{"role": "user", "content": "Convert the text to speech:<|TEXT_UNDERSTANDING_START|>"
                     f"{prompt_text} {text}<|TEXT_UNDERSTANDING_END|>"},
                    {"role": "assistant", "content": "<|SPEECH_GENERATION_START|>" + "".join(prefix)}]
            ids = self.tok.apply_chat_template(chat, tokenize=True, return_tensors="pt",
                                               continue_final_message=True).to(self.device)
            out = self.model.generate(ids, max_length=2048, eos_token_id=self.end_id, do_sample=True,
                                      top_p=1, temperature=0.8)
            gen = out[0][ids.shape[1] - len(prefix):-1]
            toks = self.tok.batch_decode(gen, skip_special_tokens=True)
            sids = [int(t[4:-2]) for t in toks if t.startswith("<|s_") and t.endswith("|>")]
            wav = self.codec.decode_code(torch.tensor(sids, device=self.device).unsqueeze(0).unsqueeze(0))
            wav = wav[0, 0, x.shape[1]:].cpu().numpy()   # generated part only
        if len(wav) == 0:
            raise RuntimeError("no generated speech after the prompt")
        sf.write(out_path, wav, 16000)
