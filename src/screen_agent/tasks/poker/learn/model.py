"""策略网络：输入一个局面的编码，输出“做哪一类动作”和“加注到多少”。"""

import torch
from torch import nn


class RiverNet(nn.Module):
    """河牌的策略网络：输入一个决策点的编码，输出各动作的频率。

    和翻牌前网络不同，它学的是求解器给出的完整频率（例如 55% 下注、45% 过牌），而不是单个动作。
    """

    def __init__(self, n_features: int, n_actions: int, hidden: int = 512, layers: int = 3, dropout: float = 0.05):
        super().__init__()
        blocks = []
        width = n_features
        for _ in range(layers):
            blocks += [nn.Linear(width, hidden), nn.GELU(), nn.Dropout(dropout)]
            width = hidden
        self.body = nn.Sequential(*blocks)
        self.head = nn.Linear(hidden, n_actions)

    def forward(self, x: torch.Tensor, legal: torch.Tensor) -> torch.Tensor:
        """返回各动作的对数概率；legal 标出按规则能做的动作，不能做的概率压到零。"""
        # 用一个很大的负数而不是负无穷：这样“频率 0 × 对数概率”仍然是 0，不会算出无效值
        logits = self.head(self.body(x)).masked_fill(~legal, -1e9)
        return torch.log_softmax(logits, dim=1)


class FlopNet(nn.Module):
    """翻牌的策略网络：输入“一手牌在一个决策点”的编码（见 flop_features.py），输出三个动作的频率。

    三个动作固定是：0 弃牌，1 过牌或跟注，2 下注或加注。学的是求解器给出的完整频率。
    比河牌的网络深：每一层在上一层的结果上做修正（残差），层数多了也容易训练。
    """

    def __init__(self, n_features: int, hidden: int = 768, layers: int = 4, dropout: float = 0.0):
        super().__init__()
        self.enter = nn.Linear(n_features, hidden)
        self.blocks = nn.ModuleList(
            nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(dropout),
                          nn.Linear(hidden, hidden))
            for _ in range(layers)
        )
        self.head = nn.Sequential(nn.LayerNorm(hidden), nn.GELU(), nn.Linear(hidden, 3))

    def forward(self, x: torch.Tensor, legal: torch.Tensor) -> torch.Tensor:
        """返回三个动作的对数概率；legal 标出这个决策点能做的动作，不能做的概率压到零。"""
        hidden = self.enter(x)
        for block in self.blocks:
            hidden = hidden + block(hidden)
        return torch.log_softmax(self.head(hidden).masked_fill(~legal, -1e9), dim=1)


class PolicyNet(nn.Module):
    """几层全连接的小网络，带两个输出头。

    kind  做哪一类动作：弃牌、过牌、跟注、加注
    size  如果加注，加注到哪一档（档位来自训练数据里出现过的加注额）
    """

    def __init__(self, n_features: int, n_sizes: int, hidden: int = 256, layers: int = 3, dropout: float = 0.1):
        super().__init__()
        blocks = []
        width = n_features
        for _ in range(layers):
            blocks += [nn.Linear(width, hidden), nn.GELU(), nn.Dropout(dropout)]
            width = hidden
        self.body = nn.Sequential(*blocks)
        self.kind = nn.Linear(hidden, 4)
        self.size = nn.Linear(hidden, n_sizes)

    def forward(self, x: torch.Tensor, legal: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """legal 标出每一类动作按规则能不能做；不能做的动作概率压成零。"""
        hidden = self.body(x)
        kind_logits = self.kind(hidden).masked_fill(~legal, float("-inf"))
        return kind_logits, self.size(hidden)
