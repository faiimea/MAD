import torch
from torch import nn
from torch.nn import functional as F
from .xception import Xception


class Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = Xception()
        del self.model.fc
        self.model.last_linear = nn.Sequential(nn.Dropout(0.5), nn.Linear(2048, 2))


class LHPF(nn.Module):
    def __init__(self):
        super().__init__()
        kernels = torch.tensor(
            [
                [
                    [0, 0, 0, 0, 0],
                    [0, -1, 2, -1, 0],
                    [0, 2, -4, 2, 0],
                    [0, -1, 2, -1, 0],
                    [0, 0, 0, 0, 0],
                ],
                [
                    [-1, 2, -2, 2, -1],
                    [2, -6, 8, -6, 2],
                    [-2, 8, -12, 8, -2],
                    [2, -6, 8, -6, 2],
                    [-1, 2, -2, 2, -1],
                ],
                [
                    [0, 0, 0, 0, 0],
                    [0, 0, 0, 0, 0],
                    [0, 1, -2, 1, 0],
                    [0, 0, 0, 0, 0],
                    [0, 0, 0, 0, 0],
                ],
            ],
            dtype=torch.float32,
        )
        self.w = nn.Parameter(
            (kernels / torch.tensor([4, 12, 2])[:, None, None])
            .unsqueeze(1)
            .repeat(3, 1, 1, 1)
        )
        self.mix = nn.Conv2d(9, 3, 1, bias=False)
        with torch.no_grad():
            self.mix.weight.copy_(torch.eye(3).repeat(1, 3)[:, :, None, None])

    def forward(self, x):
        w = self.w - self.w.mean((2, 3), keepdim=True)
        return self.mix(F.conv2d(x, w, padding=2, groups=3))


class KRFM(nn.Module):
    def __init__(self, d=728):
        super().__init__()
        self.q, self.k, self.v = [nn.Conv2d(d, d, 1, bias=False) for _ in range(3)]
        self.gamma = nn.Parameter(torch.tensor(0.02))

    def forward(self, freq, rgb):
        def flat(x):
            return x.flatten(2).transpose(1, 2).unsqueeze(1)

        a = F.scaled_dot_product_attention(
            flat(self.q(freq)), flat(self.k(freq)), flat(self.v(rgb))
        )
        return freq + self.gamma * a.squeeze(1).transpose(1, 2).reshape_as(freq)


def cdfa(x, y, alpha):
    g = alpha * F.cosine_similarity(x, y, dim=1, eps=1e-6).unsqueeze(1)
    return x + g * y, y + g * x


def aggregate(mid, last):
    side = mid.shape[2]

    def windows(z):
        return (
            z.unflatten(2, (side // 2, 2))
            .unflatten(4, (side // 2, 2))
            .transpose(3, 4)
        )

    return torch.tanh(windows(mid) * windows(last)).transpose(3, 4).reshape_as(last)
