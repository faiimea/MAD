import torch
from torch import nn
from torch.nn import functional as F

from .modules import Backbone, LHPF, KRFM, cdfa, aggregate


class MoDA(nn.Module):
    def __init__(self, classes=2, wide=True):
        super().__init__()

        self.classes = classes
        self.wide = wide
        for key in ["rgb", "srm"]:
            setattr(self, "xception_" + key, Backbone())
        self.hp = LHPF()
        self.init_extra()
        if wide:
            self.expand_inputs()

    @classmethod
    def convert(cls, source, shared=False):
        from copy import deepcopy

        instance = deepcopy(source)
        instance.__class__ = cls
        instance.classes = source.head[-1].out_features
        instance.expand_inputs(shared)
        return instance

    def expand_inputs(self, shared=False):
        self.wide = True
        for idx, branch in enumerate((self.xception_rgb, self.xception_srm)):
            block = branch.model.block3
            sep = block.rep[1]
            for parent, key in ((block, "skip"), (sep, "conv1"), (sep, "pointwise")):
                old = getattr(parent, key)
                depth = old.groups > 1
                wide = nn.Conv2d(
                    512,
                    512 if depth else old.out_channels,
                    old.kernel_size,
                    old.stride,
                    old.padding,
                    groups=512 if depth else 1,
                    bias=False,
                )
                w = old.weight.detach()
                other = w if shared or depth else torch.zeros_like(w)
                pair = [w, other] if idx == 0 else [other, w]
                with torch.no_grad():
                    wide.weight.copy_(torch.cat(pair, dim=0 if depth else 1))
                setattr(parent, key, wide)

    def init_extra(self):
        classes = self.classes
        self.alpha = nn.Parameter(torch.full((3,), 0.02))
        self.focus = nn.ModuleList(KRFM() for _ in range(3))
        self.mid = nn.Conv2d(64 + 128 + 256 + 728 * 3, 512, 1)
        self.last = nn.Conv2d(4096, 512, 1)
        self.head = nn.Sequential(
            nn.BatchNorm2d(512),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.25),
            nn.Linear(512, classes),
        )

    def features(self, x):
        side = (x.shape[2] + 31) // 32
        r = self.xception_rgb.model
        f = self.xception_srm.model
        y = self.hp(x)
        mids = []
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
                x = y = torch.cat((x, y), 1)
            x = getattr(r, fn)(x)
            y = getattr(f, fn)(y)
            if i < 3:
                x, y = cdfa(x, y, self.alpha[i])
                x, y = F.relu(x), F.relu(y)
            else:
                y = self.focus[i - 3](y, x)
            mids.append(F.adaptive_avg_pool2d(y, (side, side)))
        last = self.last(torch.cat([r.fea_part3(x), f.fea_part3(y)], 1))
        mid = self.mid(torch.cat(mids, 1))
        return aggregate(mid, last)

    def forward(self, x):
        return self.head(self.features(x))
