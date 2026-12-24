"""轻量时序分类器与三路输入的归一化参数。"""

import torch
from torch import nn
from torch.nn import functional as F

N = 16


class Scan(nn.Module):
    """Small causal Mamba-style branch, PyTorch reference recurrence, trained locally."""

    def __init__(self, dim):
        super().__init__()
        self.proj = nn.Linear(dim, 2 * N)
        self.conv = nn.Conv1d(N, N, 4, padding=3, groups=N)
        self.params = nn.Linear(N, 1 + 2 * 4, bias=False)
        self.delta = nn.Linear(1, N)
        nn.init.constant_(self.delta.bias, -2)
        self.A = nn.Parameter(torch.arange(1, 5.0).log().repeat(N, 1))
        self.D = nn.Parameter(torch.ones(N))
        self.out = nn.Linear(N, N)

    def forward(self, x):
        u, z = self.proj(x).chunk(2, -1)
        u = F.silu(self.conv(u.transpose(1, 2))[:, :, : x.size(1)].transpose(1, 2))
        t, b, c = self.params(u).split([1, 4, 4], -1)
        dt = F.softplus(self.delta(t))
        decay = torch.exp(-dt.unsqueeze(-1) * self.A.exp())
        feat = (u * dt).unsqueeze(-1) * b.unsqueeze(2)
        h = 0
        seq = []
        for a, v in zip(decay.unbind(1), feat.unbind(1)):
            h = a * h + v
            seq.append(h)
        y = (torch.stack(seq, 1) * c.unsqueeze(2)).sum(-1) + u * self.D
        return self.out(y * F.silu(z)).mean(1)


class Classifier(nn.Module):
    def __init__(self, x):
        super().__init__()
        self.enc = nn.ModuleList([Scan(a.size(-1)) for a in x])
        self.head = nn.Sequential(nn.Dropout(0.25), nn.Linear(N * len(x), 3))
        for i, a in enumerate(x):
            self.register_buffer("mu" + str(i), a.mean((0, 1)))
            self.register_buffer("sd" + str(i), a.std((0, 1)).clamp_min(1e-5))

    def forward(self, x):
        x = [
            ((a - getattr(self, "mu" + str(i))) / getattr(self, "sd" + str(i))).clamp(-5, 5)
            for i, a in enumerate(x)
        ]
        return self.head(torch.cat([net(a) for net, a in zip(self.enc, x)], -1))
