import torch
from torch import nn
from torch.nn import functional as F

from .modules import cdfa

VARIANTS = ("spatial", "frequency", "sum", "sum_krfm", "cdfa", "cdfa_krfm")


class Ablation(nn.Module):
    def __init__(self, kind, m, wide=False):
        super().__init__()
        assert kind in VARIANTS
        self.kind = kind
        self.wide = wide
        if kind != "frequency":
            self.xception_rgb = m.xception_rgb
        if kind != "spatial":
            self.xception_srm = m.xception_srm
            self.hp = m.hp
        if kind.endswith("krfm"):
            self.focus = m.focus
        if kind.startswith("cdfa"):
            self.alpha = m.alpha
            self.last = m.last
        else:
            self.last = nn.Conv2d(2048, 512, 1)
        self.head = m.head

    def forward(self, z):
        x = z if hasattr(self, "xception_rgb") else None
        y = self.hp(z) if hasattr(self, "hp") else None
        for i, fn in enumerate(
            (
                "fea_part1_0",
                "fea_part1_1",
                "fea_part1_2",
                "fea_part1_3",
                "fea_part2_0",
                "fea_part2_1",
            )
        ):
            if i == 3 and self.wide:
                x = y = torch.cat([x, y], 1)
            if x is not None:
                x = getattr(self.xception_rgb.model, fn)(x)
            if y is not None:
                y = getattr(self.xception_srm.model, fn)(y)
            if i < 3:
                if hasattr(self, "alpha"):
                    x, y = cdfa(x, y, self.alpha[i])
                if x is not None:
                    x = F.relu(x)
                if y is not None:
                    y = F.relu(y)
            elif hasattr(self, "focus"):
                y = self.focus[i - 3](y, x)
        if x is not None:
            x = self.xception_rgb.model.fea_part3(x)
        if y is not None:
            y = self.xception_srm.model.fea_part3(y)
        if x is None:
            v = y
        elif y is None:
            v = x
        elif hasattr(self, "alpha"):
            v = torch.cat((x, y), 1)
        else:
            v = x + y
        return self.head(self.last(v))
