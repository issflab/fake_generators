"""Train an RVC v2 model for one speaker (name = RVC_EXP, data = RVC_TRAINSET) with the official WebUI training functions (webui.py), in order:
preprocess_dataset -> extract_f0_feature (rmvpe on GPU + HuBERT features) -> click_train -> train_index.
Settings: WebUI defaults (40k, v2, f0 rmvpe, pretrained_v2 f0G40k/f0D40k, speaker 0) except total_epoch
200 (default 20 is meant for a quick test; 200 is the usual setting for ~10-30 min of clean data),
save_every 50, batch size 8, save latest only = no, cache to GPU = no. Data: RVC_TRAINSET (default generators/rvc/trainset/)."""
import os
import shutil
import sys
from pathlib import Path

D = Path(__file__).resolve().parent
os.chdir(D / "repo"); sys.path.insert(0, str(D / "repo"))
# the WebUI's training subprocesses (python train/*.py) import repo packages: repo root must be on PYTHONPATH
# and PYTHONSAFEPATH=1 stops Python 3.12 putting train/ first on sys.path, where train/train.py shadows the
# train package ("cannot import name 'utils' from partially initialized module 'train'")
os.environ["PYTHONPATH"] = str(D / "repo") + os.pathsep + os.environ.get("PYTHONPATH", "")
os.environ["PYTHONSAFEPATH"] = "1"
sys.argv = [sys.argv[0]]
import types  # noqa: E402

# webui.py builds and launches the Gradio app at import time (no __main__ guard); execute only the part before
# the UI ("with gr.Blocks(") so the training functions are defined without starting a server.
_src = (D / "repo" / "webui.py").read_text(encoding="utf8")
W = types.ModuleType("webui"); W.__file__ = str(D / "repo" / "webui.py")
exec(compile(_src[:_src.index("with gr.Blocks(")], W.__file__, "exec"), W.__dict__)

EXP, EPOCHS, SAVE, BATCH = os.environ.get("RVC_EXP", "speaker"), int(os.environ.get("RVC_EPOCHS", 200)), 50, 8
TRAINSET = Path(os.environ.get("RVC_TRAINSET", D / "trainset"))   # folder of the target speaker's wavs (10-20 min)


def drain(gen, label):
    last = None
    for out in gen:
        last = out
        txt = out[0] if isinstance(out, tuple) else out
        print(f"[{label}] {str(txt)[-300:]}", flush=True)
    return last


LOGS = D / "repo" / "logs" / EXP


def need(path, label):
    if not path.exists() or (path.is_dir() and not any(path.iterdir())):
        sys.exit(f"STOP: {label} produced no {path}")


drain(W.preprocess_dataset(str(TRAINSET), EXP, "40k", 8), "preprocess")
need(LOGS / "0_gt_wavs", "preprocess")
drain(W.extract_f0_feature("0", 8, "rmvpe", True, EXP, "v2", "0"), "f0+features")
need(LOGS / "3_feature768", "feature extraction")
yes, no = W.i18n("是"), W.i18n("否")
drain(W.click_train(EXP, "40k", True, 0, SAVE, EPOCHS, BATCH, no, "assets/pretrained_v2/f0G40k.pth",
                    "assets/pretrained_v2/f0D40k.pth", "0", no, no, "v2"), "train")
need(D / "repo" / "assets" / "weights" / f"{EXP}.pth", "training")
drain(W.train_index(EXP, "v2"), "index")
w = D / "repo" / "assets" / "weights"
print("weights:", sorted(p.name for p in w.glob("*.pth")))
print("indexes:", sorted(str(p) for p in (D / "repo" / "logs" / EXP).glob("*.index")))
