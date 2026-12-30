import torch

from .ablation import Ablation, VARIANTS
from .moda import MoDA

__all__ = ["MoDA", "Ablation", "VARIANTS", "build", "load_weights"]


def build(task, initial=False):
    if task in VARIANTS:
        wide = task.startswith("cdfa") and (not initial or task == "cdfa_krfm")
        return Ablation(task, MoDA(wide=wide), wide)
    return MoDA(classes=4 if task == "trace" else 2)


def load_weights(model, path):
    state = torch.load(path, map_location="cpu", weights_only=True)["state_dict"]
    if getattr(model, "kind", None) == "cdfa_krfm":
        state = {k: v for k, v in state.items() if not k.startswith("mid.")}
    model.load_state_dict(state)
    return model
