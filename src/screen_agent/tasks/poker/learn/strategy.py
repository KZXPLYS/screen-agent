"""把训练好的网络包装成策略，接进模拟器。"""

import random
from pathlib import Path

import numpy as np
import torch

from ....paths import DATA_DIR
from ..spot import Move, Spot
from ..strategies import Baseline
from .features import KINDS, PREFLOP_FEATURES, encode_preflop, legal_kinds
from .model import PolicyNet, RiverNet

PREFLOP_MODEL = DATA_DIR / "models" / "preflop_policy.pt"
RIVER_MODEL = DATA_DIR / "models" / "river_policy.pt"


class PreflopPolicy:
    """加载翻牌前网络，对一个局面给出各类动作的概率和加注额。"""

    def __init__(self, path: Path = PREFLOP_MODEL) -> None:
        if not path.exists():
            raise FileNotFoundError(f"还没有训练好的模型：{path}。先运行 python -I scripts/train_preflop.py")
        # weights_only=True：只读取数字和基本类型，不执行文件里的任何代码
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved["features"] != PREFLOP_FEATURES or saved["kinds"] != KINDS:
            raise ValueError("模型是用旧的输入格式训练的，需要重新训练")
        self.sizes: list[float] = saved["sizes"]
        self._net = PolicyNet(len(PREFLOP_FEATURES), len(self.sizes), hidden=saved["hidden"])
        self._net.load_state_dict(saved["state"])
        self._net.eval()

    @torch.no_grad()
    def evaluate(self, spot: Spot) -> tuple[dict[str, float], float]:
        """返回（每类动作的概率, 如果加注则加注到多少）。按规则做不了的动作概率为 0。"""
        x = torch.tensor([encode_preflop(spot)], dtype=torch.float32)
        legal = torch.tensor([legal_kinds(spot)])
        kind_logits, size_logits = self._net(x, legal)
        probabilities = kind_logits.softmax(1)[0].tolist()
        return dict(zip(KINDS, probabilities)), self.sizes[size_logits[0].argmax().item()]

    @torch.no_grad()
    def kind_probabilities(self, spots: list[Spot]) -> dict[str, np.ndarray]:
        """一次算很多个局面：返回 动作类别 -> 每个局面做这类动作的概率。"""
        x = torch.tensor([encode_preflop(spot) for spot in spots], dtype=torch.float32)
        legal = torch.tensor([legal_kinds(spot) for spot in spots])
        probabilities = self._net(x, legal)[0].softmax(1).numpy()
        return {kind: probabilities[:, i] for i, kind in enumerate(KINDS)}


class LearnedPreflop(Baseline):
    """翻牌前听网络的，翻牌后沿用基线的规则。

    训练数据里每个局面只有求解器的一个最优动作，所以这里直接选概率最高的那个动作。
    网络只学过 6 人桌，其他人数时退回基线的规则。
    """

    name = "网络翻牌前"

    def __init__(self, policy: PreflopPolicy | None = None) -> None:
        self._policy = policy or PreflopPolicy()

    def _preflop(self, spot: Spot) -> Move:
        if spot.players != 6:
            return super()._preflop(spot)

        probabilities, raise_to = self._policy.evaluate(spot)
        kind = max(probabilities, key=probabilities.get)
        reason = f"网络：{kind} {probabilities[kind]:.0%}"
        if kind != "raise":
            return Move(kind, reason=reason)
        # 网络给的加注额来自训练数据里的固定档位，实战里可能低于最小加注额，拉回合规范围
        raise_to = min(max(raise_to, spot.min_raise_to_bb), spot.max_raise_to_bb)
        return Move("raise", raise_to_bb=raise_to, reason=reason)


class RiverPolicy:
    """加载河牌网络，对一个决策点给出各动作的频率。"""

    def __init__(self, path: Path = RIVER_MODEL) -> None:
        from .river_data import ACTIONS, RIVER_FEATURES

        if not path.exists():
            raise FileNotFoundError(f"还没有训练好的河牌模型：{path}。先运行 python scripts/train_river.py")
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved["features"] != list(RIVER_FEATURES) or saved["actions"] != ACTIONS:
            raise ValueError("河牌模型是用旧的输入格式训练的，需要重新训练")
        self.actions: list[str] = ACTIONS
        # 均衡打法下“面对下注弃牌率”和“攻击频率”的平均值，用来判断对手偏离了多少
        self.fold_reference, self.aggression_reference = saved["reference"]
        self._net = RiverNet(len(RIVER_FEATURES), len(ACTIONS), hidden=saved["hidden"])
        self._net.load_state_dict(saved["state"])
        self._net.eval()

    @torch.no_grad()
    def frequencies(self, features: list[float], legal: list[bool]) -> dict[str, float]:
        """返回每个动作的频率；按规则做不了的动作频率为 0。"""
        x = torch.tensor([features], dtype=torch.float32)
        log_probabilities = self._net(x, torch.tensor([legal]))
        return dict(zip(self.actions, log_probabilities.exp()[0].tolist()))


class LearnedRiver(LearnedPreflop):
    """翻牌前和河牌听网络的，翻牌和转牌沿用基线的规则。

    河牌网络只学过“两人、河牌”的局面，所以只在河牌上只剩一个对手时使用，其余情况退回规则。
    它输出的是各动作的频率，这里按频率随机选一个动作（同一个局面每次选的结果相同，方便重放）。
    对手的河牌统计够多时，会作为输入交给网络，让它按对手的习惯调整。
    """

    name = "网络河牌（看对手）"

    # 和生成训练数据时用的下注尺度一致
    BET_SMALL, BET_BIG, RAISE = 0.33, 0.75, 0.75
    MAX_RAISES = 2
    # 对手的统计至少要有这么多次机会才使用；机会越多越相信它（机会数 / (机会数 + TRUST)）
    MIN_CHANCES, TRUST = 10, 20
    use_opponent_stats = True  # 关掉后模型不看对手的统计，按均衡打

    def __init__(self, policy: PreflopPolicy | None = None, river: RiverPolicy | None = None) -> None:
        from .ranges import RangeEstimator

        super().__init__(policy)
        self._river = river or RiverPolicy()
        self._ranges = RangeEstimator(self._policy)
        self.river_decisions = 0  # 河牌网络做了多少次决定，用来统计它实际用上了多少

    def _postflop(self, spot: Spot) -> Move:
        if spot.street != "河牌" or spot.players != 6 or spot.active_opponents() != 1:
            return super()._postflop(spot)
        estimate = self._ranges.estimate(spot)
        if estimate is None:
            return super()._postflop(spot)
        self.river_decisions += 1
        return self._decide_river(spot, *estimate)

    def river_features(self, spot: Spot, mine, his, rival, my_index: int) -> list[float]:
        """把实战中的河牌局面编码成模型的输入，算法和训练时完全相同。"""
        from .ranges import is_in_position
        from .river_data import _board_features, hand_and_range_features, situation_features

        per_hand, whole_range = hand_and_range_features(
            mine.hands, mine.equity, mine.weights, mine.category, his.hands, his.equity, his.weights
        )
        own = [a for a in spot.history if a.street == "河牌" and a.position == spot.position]
        river = [a for a in spot.history if a.street == "河牌"]
        preflop_raises = [a for a in spot.history if a.street == "翻牌前" and a.kind == "raise"]
        situation = situation_features(
            is_ip=is_in_position(spot.position, rival.position),
            is_aggressor=bool(preflop_raises) and preflop_raises[-1].position == spot.position,
            pot_now=spot.pot_bb,
            # 双方里筹码较少的一方决定了还能打多大
            remaining=min(spot.stack_bb, rival.stack_bb + spot.to_call_bb),
            to_call=spot.to_call_bb,
            raises=len(spot.raises()),
            i_checked=bool(own) and own[0].kind == "check",
            i_bet=any(a.kind == "raise" for a in own),
            rival_checked=bool(river) and river[-1].kind == "check" and river[-1].position == rival.position,
        )
        return (list(per_hand[my_index]) + whole_range + situation + _board_features(spot.board)
                + self.opponent_tendency(rival))

    def opponent_tendency(self, rival) -> list[float]:
        """把对手在河牌的统计（面对下注弃牌率、攻击频率）变成模型的三项对手输入。

        统计的机会数太少时不用；够用时也按机会数打折，样本越少越接近“不了解对手”。
        """
        from .river_data import UNKNOWN_TENDENCY, tendency_features

        stats = rival.stats
        if not self.use_opponent_stats or stats is None:
            return list(UNKNOWN_TENDENCY)
        fold, aggression = stats.river.fold_to_bet, stats.river.aggression
        if max(fold.chances, aggression.chances) < self.MIN_CHANCES:
            return list(UNKNOWN_TENDENCY)

        def trust(chances: int) -> float:
            return chances / (chances + self.TRUST)

        return tendency_features(
            fold.value if fold.chances else self._river.fold_reference, self._river.fold_reference,
            aggression.value if aggression.chances else self._river.aggression_reference, self._river.aggression_reference,
            fold_confidence=trust(fold.chances), aggression_confidence=trust(aggression.chances),
        )

    def _decide_river(self, spot: Spot, mine, his, rival, my_index: int) -> Move:
        can_raise = spot.min_raise_to_bb is not None
        if spot.to_call_bb == 0:
            legal = {"check": True, "bet_small": can_raise, "bet_big": can_raise}
        else:
            legal = {"fold": True, "call": True, "raise": can_raise and len(spot.raises()) < self.MAX_RAISES}
        frequencies = self._river.frequencies(
            self.river_features(spot, mine, his, rival, my_index),
            [legal.get(action, False) for action in self._river.actions],
        )

        # 按频率随机选；随机数由这个局面决定，所以同一个局面总是选同一个动作
        rng = random.Random(f"{spot.hero_cards}{spot.board}{len(spot.history)}")
        names = [a for a in frequencies if frequencies[a] > 0]
        choice = rng.choices(names, [frequencies[a] for a in names])[0]
        shown = " / ".join(f"{a} {frequencies[a]:.0%}" for a in names)
        reason = f"河牌网络：{shown}；摊牌胜率 {mine.equity[my_index]:.0%}"

        if choice in ("fold", "check", "call"):
            return Move(choice, reason=reason)
        if choice == "raise":
            to = spot.bet_bb + spot.to_call_bb + self.RAISE * (spot.pot_bb + spot.to_call_bb)
        else:
            to = spot.bet_bb + (self.BET_SMALL if choice == "bet_small" else self.BET_BIG) * spot.pot_bb
        return Move("raise", raise_to_bb=min(max(to, spot.min_raise_to_bb), spot.max_raise_to_bb), reason=reason)


class LearnedRiverNoStats(LearnedRiver):
    """和 LearnedRiver 完全一样，只是不看对手的统计。用来对比“看不看对手”的差别。"""

    name = "网络河牌（不看对手）"
    use_opponent_stats = False
