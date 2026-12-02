"""Save / load the three fp32 variants (baseline, pruned, distilled) trained by train_variants.py."""
import torch

from common import ckpt_path
from models import TeacherCNN, make_student, make_teacher

NAMES = ("baseline", "pruned", "distilled")


def save_variant(cfg, name, seed, model):
    state = {k: v.cpu() for k, v in model.state_dict().items()}
    blob = {"widths": list(model.widths), "state": state} if name == "pruned" else state
    torch.save(blob, ckpt_path(cfg, f"{name}_s{seed}"))


def load_variant(cfg, name, seed=42):
    ck = torch.load(ckpt_path(cfg, f"{name}_s{seed}"), map_location="cpu")
    if name == "baseline":
        m = make_teacher(cfg)
    elif name == "pruned":
        m = TeacherCNN(ck["widths"], cfg["baseline"]["hidden"], cfg["baseline"]["dropout"])
        ck = ck["state"]
    else:
        m = make_student(cfg)
    m.load_state_dict(ck)
    return m.eval()
