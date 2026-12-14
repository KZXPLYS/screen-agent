"""实战时用翻牌网络：不用求解器，直接给出翻牌这条街每个决策点上每手牌的打法。

求解器解翻牌要十几秒；网络把同样的内容一次算出来（约 0.1 秒）：
    1. 按求解器建树的规则，列出翻牌这条街的全部决策点（最多 10 个）；
    2. 算每手牌的牌力和胜率（flop_features.py）；
    3. 把“每个决策点 × 1326 手牌”一起交给网络，得到每手牌三个动作的频率。

决策点写成和求解器返回的一样的格式（player、pot、put、actions），这样在树上对应动作、
把树上的金额换算成实际金额，都可以沿用 gtopen_strategy.py 里现成的代码。
"""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from ....paths import DATA_DIR
from .flop_data import PAIRS, SLOT, combo_id, profile_row
from .flop_features import HAND_DIM, PATHS, context_features, hand_features, range_shape
from .model import FlopNet

# 求解器建翻牌树的规则（和 gtopen_strategy.py 里 MENU["翻牌"] 以及求解器自己的设置一致；
# 用 3000 个局面的数据核对过，见 scripts/check_flop_policy.py）
BET = 0.66  # 下注：底池的 66%
RAISE = 3.0  # 加注：加到对方下注的 3 倍
MAX_RAISES = 3  # 一条街最多加注 3 次（不算第一次下注）
ALLIN_AT = 0.67  # 下注或加注到的数量达到筹码的 67% 时，直接变成全押


def flop_tree(pot: float, stack: float) -> dict[str, dict]:
    """翻牌这条街的全部决策点：路线 -> 决策点。

    路线里的数字是依次选了第几个动作（没人下注时 0 过牌 1 下注；面对下注时 0 弃牌 1 跟注 2 加注）。
    金额的含义和求解器相同：pot 是此时的底池，put 是双方各自已经投入的总数（含翻牌前各一半），
    动作的 amount 是做完这个动作后，这条街他一共下注到多少。
    """
    nodes: dict[str, dict] = {}
    start = pot / 2

    def sized(to: float) -> tuple[float, bool]:
        allin = to >= ALLIN_AT * stack
        return (stack, True) if allin else (to, False)

    def add(path: str, player: int, level: float, street: tuple[float, float], raises: int) -> None:
        bigger = None
        if level == 0:
            actions = [{"label": "Check", "kind": "check", "amount": 0.0}]
            bigger = sized(BET * pot)
            kind = "bet"
        else:
            actions = [{"label": "Fold", "kind": "fold", "amount": 0.0},
                       {"label": "Call", "kind": "call", "amount": level}]
            if raises < MAX_RAISES and level < stack:
                bigger = sized(RAISE * level)
            kind = "raise"
        if bigger is not None:
            to, allin = bigger
            actions.append({"label": "All-in" if allin else f"{kind.title()} {to:.2f}", "kind": kind, "amount": to})
        nodes[path] = {"node_type": "action", "path": path, "player": player, "pot": pot + sum(street),
                       "put": [start + street[0], start + street[1]], "actions": actions}
        if level == 0 and player == 0:
            add(path + "0", 1, 0.0, street, raises)  # 先行动的一方过牌，轮到后行动的一方
        if bigger is not None:
            after = list(street)
            after[player] = bigger[0]
            add(path + str(len(actions) - 1), 1 - player, bigger[0], (after[0], after[1]),
                raises + (level > 0))

    add("", 0, 0.0, (0.0, 0.0), 0)
    return nodes


def range_weights(weights: dict[str, float], board: tuple[str, ...], must_have: frozenset | None,
                  min_weight: float) -> np.ndarray:
    """估计出的范围（牌 -> 权重）-> 1326 手牌各自的权重，做法和交给求解器时一样：

    最大的权重算 1；低于 min_weight 的牌去掉；must_have 是我自己的牌，它至少按 min_weight 留在范围里。
    """
    taken = set(board)
    usable = {c: w for c, w in weights.items() if c[:2] not in taken and c[2:] not in taken}
    top = max(usable.values(), default=0.0)
    out = np.zeros(len(PAIRS), dtype=np.float32)
    if top <= 0:
        return out
    for combo, weight in usable.items():
        share = weight / top
        if share >= min_weight:
            out[combo_id(combo)] = round(share, 3)
    if must_have is not None:
        first, second = sorted(must_have)
        mine = combo_id(first + second)
        out[mine] = max(out[mine], min_weight)
    return out


@dataclass
class FlopSolution:
    """一个翻牌局面的全部内容，相当于求解器解完之后的那棵树（只有翻牌这条街）。"""

    nodes: dict[str, dict]  # 路线 -> 决策点；每个决策点多一项 strategy[1326, 3]：行动方每手牌三个动作的频率
    weights: np.ndarray  # [2, 1326] 翻牌开始时双方的范围
    pot: float
    steps: list[tuple[str, int]] = field(default_factory=list)  # 已经在树上走过的（决策点, 做了三个动作里的哪一个）
    path: str = ""  # 走到了哪里
    consumed: int = 0  # 翻牌这条街已经有多少个动作对应到了树上

    def reached(self) -> np.ndarray:
        """按已经走过的动作，双方每手牌现在还有多大可能：开始时的权重 × 他每一步这么做的频率。"""
        reach = self.weights.astype(np.float64).copy()
        for path, slot in self.steps:
            node = self.nodes[path]
            reach[node["player"]] *= node["strategy"][:, slot]
        return reach


class FlopPolicy:
    """载入训练好的翻牌网络（scripts/train_flop.py 的产物），对一个翻牌局面给出全部决策点的打法。"""

    def __init__(self, path: Path | None = None, device: str | None = None) -> None:
        path = path or DATA_DIR / "models" / "flop_policy.pt"
        if not path.exists():
            raise FileNotFoundError(f"没有找到翻牌网络：{path}\n请先运行 python scripts/train_flop.py")
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        saved = torch.load(path, map_location=self.device, weights_only=False)
        if saved["hand_dim"] != HAND_DIM or list(saved["paths"]) != list(PATHS):
            raise ValueError(f"{path.name} 是用旧的输入格式训练的，需要重新训练")
        self._compact = bool(saved.get("compact", False))
        self._model = FlopNet(saved["context_dim"] + HAND_DIM, hidden=saved["hidden"], layers=saved["layers"])
        self._model.load_state_dict(saved["state"])
        self._model.to(self.device).eval()

    @torch.no_grad()
    def evaluate(self, board: tuple[str, ...], weights: np.ndarray, pot: float, stack: float, rival_seat: int,
                 initiative: int | None, profile: dict | None, trust: float | None = None) -> FlopSolution:
        """board 是翻牌三张（如 "Ks"）；weights[2, 1326] 是双方的范围（先行动的一方在前，见 range_weights）；
        profile 是对手的统计（GTOpen 的 profile_locks 要的格式），None 表示不看对手、按均衡打。

        trust 是对统计信多少（None 或 1 是完全相信）。网络只学过“完全相信”和“没有统计”两种，
        信一部分时把这两种的结果按比例掺在一起：对手有 trust 的可能按统计打，其余按均衡打。
        """
        device = self.device
        weights = np.asarray(weights, dtype=np.float32)
        tree = flop_tree(pot, stack)
        paths = list(tree)
        cards = torch.tensor([_card_number(c) for c in board], device=device)
        features = hand_features(cards, torch.as_tensor(weights, device=device))

        def one(value: float) -> torch.Tensor:
            return torch.tensor([value], dtype=torch.float32, device=device)

        spot = {"board": cards[None], "pot": one(pot), "stack": one(stack),
                "rival_seat": torch.tensor([rival_seat], device=device),
                "initiative": torch.tensor([-1 if initiative is None else initiative], device=device),
                "class_range": features["class_range"][None], "range_equity": features["range_equity"][None],
                "range_shape": range_shape(features["seat"])[None]}
        players = torch.tensor([tree[p]["player"] for p in paths], device=device)
        available = torch.zeros(len(paths), 3, dtype=torch.bool, device=device)
        bet_to, allin = [], []
        for row, p in enumerate(paths):
            for action in tree[p]["actions"]:
                available[row, SLOT[action["kind"]]] = True
            bigger = [a for a in tree[p]["actions"] if a["kind"] in ("bet", "raise")]
            bet_to.append(bigger[0]["amount"] if bigger else 0.0)
            allin.append(bool(bigger) and bigger[0]["label"] == "All-in")
        node = {"spot": torch.zeros(len(paths), dtype=torch.long, device=device),
                "path": torch.tensor([PATHS.index(p) for p in paths], device=device), "player": players,
                "pot": torch.tensor([tree[p]["pot"] for p in paths], dtype=torch.float32, device=device),
                "put": torch.tensor([tree[p]["put"] for p in paths], dtype=torch.float32, device=device),
                "available": available, "bet_to": torch.tensor(bet_to, dtype=torch.float32, device=device),
                "allin": torch.tensor(allin, device=device)}
        rows = torch.arange(len(paths), device=device).repeat_interleave(len(PAIRS))
        hands = torch.arange(len(PAIRS), device=device).repeat(len(paths))

        def ask(stats: dict | None) -> torch.Tensor:
            spot["profile"] = torch.tensor([profile_row(stats)], dtype=torch.float32, device=device)
            context = context_features(spot, node, self._compact)
            x = torch.cat([context[rows], features["static"][hands], features["seat"][players[rows], hands]], dim=1)
            return self._model(x, available[rows]).exp().reshape(len(paths), len(PAIRS), 3)

        strategy = ask(profile)
        if profile is not None and trust is not None and trust < 1:
            strategy = trust * strategy + (1 - trust) * ask(None)
        strategy = strategy.cpu().numpy()
        for row, p in enumerate(paths):
            tree[p]["strategy"] = strategy[row]
        return FlopSolution(tree, weights, pot)


def _card_number(card: str) -> int:
    return "23456789TJQKA".index(card[0]) * 4 + "cdhs".index(card[1])
