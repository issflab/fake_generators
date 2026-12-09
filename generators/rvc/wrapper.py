"""RVC v2 (40 kHz, rmvpe F0, HuBERT-base content) with a model trained on the target speaker's audio
(generators/rvc/train_rvc.py). Runs the official offline CLI (infer/cli.py) per clip with its defaults:
pitch 0 (male source -> male target), f0 rmvpe, index_rate 0.75, rms_mix_rate 1.0, protect 0.33.
Input = a source utterance by another speaker (no prompt)."""
import os
import sys
from pathlib import Path

D = Path(__file__).resolve().parent
EXP = os.environ.get("RVC_EXP", "speaker")   # name given to train_rvc.py (RVC_EXP)
MODEL = D / "repo" / "assets" / "weights" / f"{EXP}.pth"


class Generator:
    def __init__(self, device):
        os.chdir(D / "repo"); sys.path.insert(0, str(D / "repo"))
        from infer import cli

        self.cli = cli
        idx = sorted((D / "repo" / "logs" / EXP).glob("added_*.index")) + sorted((D / "repo" / "assets" / "indices").glob(f"*{EXP}*.index"))
        if not MODEL.exists() or not idx:
            raise FileNotFoundError("trained RVC model/index missing: run train_rvc.py first")
        self.index = str(idx[0])

    def generate(self, source_wav, prompt_wav, prompt_text, out_path, seed):
        rc = self.cli.main(["--model", str(MODEL), "--input", source_wav, "--output", out_path, "--index", self.index,
                            "--overwrite", "--format", "wav"])
        if rc not in (None, 0):
            raise RuntimeError(f"rvc cli returned {rc}")
