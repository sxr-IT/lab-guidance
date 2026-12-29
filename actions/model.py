# 轻量时序网络。输入按批次、时间、特征排列，每条支路先概括一段动作，再把各支路的结果合并。
"""轻量时序分类器与三路输入的归一化参数。"""

import torch
from torch import nn
from torch.nn import functional as F

N = 16


# 每个通道维护一小组记忆值，按时间从前往后更新，因此当前状态只使用当前及过去的输入。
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
        # 把投影后的特征分成两份。u 提供内容，z 像开关一样调节哪些内容能输出。
        u, z = self.proj(x).chunk(2, -1)
        u = F.silu(self.conv(u.transpose(1, 2))[:, :, : x.size(1)].transpose(1, 2))
        t, b, c = self.params(u).split([1, 4, 4], -1)
        # softplus 让步长为正。步长越大，下一行的衰减系数越小，旧信息保留得越少。
        dt = F.softplus(self.delta(t))
        decay = torch.exp(-dt.unsqueeze(-1) * self.A.exp())
        feat = (u * dt).unsqueeze(-1) * b.unsqueeze(2)
        h = 0
        seq = []
        for a, v in zip(decay.unbind(1), feat.unbind(1)):
            # 递推公式。新记忆等于上一步记忆乘保留比例，再加当前输入。循环一次对应一个时间步。
            h = a * h + v
            seq.append(h)
        # 把各时刻的记忆读出并加上输入直连项。最后沿时间维取平均，得到整个窗口的表示。
        y = (torch.stack(seq, 1) * c.unsqueeze(2)).sum(-1) + u * self.D
        return self.out(y * F.silu(z)).mean(1)


# 每一路输入各用一个 Scan。分类头将拼接后的向量映射为持稳、倾倒、摇瓶三个原始分数。
class Classifier(nn.Module):
    def __init__(self, x):
        super().__init__()
        self.enc = nn.ModuleList([Scan(a.size(-1)) for a in x])
        self.head = nn.Sequential(nn.Dropout(0.25), nn.Linear(N * len(x), 3))
        for i, a in enumerate(x):
            # 保存训练时各特征的均值和标准差。推理时使用同一尺度，避免不同量纲互相干扰。
            self.register_buffer("mu" + str(i), a.mean((0, 1)))
            self.register_buffer("sd" + str(i), a.std((0, 1)).clamp_min(1e-5))

    def forward(self, x):
        # 标准化先减均值再除标准差，随后限制在正负 5 之间，减弱极端值影响。
        x = [
            ((a - getattr(self, "mu" + str(i))) / getattr(self, "sd" + str(i))).clamp(-5, 5)
            for i, a in enumerate(x)
        ]
        return self.head(torch.cat([net(a) for net, a in zip(self.enc, x)], -1))
