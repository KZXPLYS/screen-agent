"""实战时估计双方到河牌时的范围，并算出河牌模型需要的牌力数字。

训练时双方的范围是已知的；实战时只能根据每个人做过的动作去推：
    翻牌前  用翻牌前网络问“每一种起手牌，在他当时的处境下有多大可能做出他实际做的动作”
    翻牌后  按他在翻牌和转牌做过什么，粗略地去掉范围里的一部分

翻牌后的收窄规则和生成训练数据时用的几种范围形状对应，是经验性的近似，不是求解出来的。
对手的统计数据在这里起作用：入池很多的对手，范围给得更宽。
"""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from ..spot import Action, OpponentView, Spot
from .pokerbench import preflop_spot
from .river import _POSTFLOP_ORDER, _classes, _solver, combos
from .strategy import PreflopPolicy

_CLASSES = _classes()  # 169 种起手牌：(名字, 一手代表牌)
_CARD_INDEX = {rank + suit: i for i, (rank, suit) in enumerate((r, s) for r in "23456789TJQKA" for s in "cdhs")}
_REMOVED = 0.15  # 和生成训练数据时一致：被去掉的牌保留的权重


@lru_cache(maxsize=256)
def board_strengths(board: tuple[str, ...]) -> dict[frozenset, tuple[str, int, int]]:
    """这个牌面上每一手可能的牌 -> (写法, 牌力排名, 牌型)。排名是整数，越大越强，相同表示平手。"""
    river_holdem = _solver()[0]
    board_ids = river_holdem.parse_cards(board)
    hands = [h for name, _ in _CLASSES for h in combos(name) if h[:2] not in board and h[2:] not in board]
    strengths = [river_holdem.evaluate_7(river_holdem.parse_cards([h[:2], h[2:]]) + board_ids) for h in hands]
    rank = {strength: i for i, strength in enumerate(sorted(set(strengths)))}
    return {frozenset((h[:2], h[2:])): (h, rank[s], s[0]) for h, s in zip(hands, strengths)}


def showdown_equity(ranks: np.ndarray, cards: np.ndarray, rival_ranks: np.ndarray, rival_cards: np.ndarray,
                    rival_weights: np.ndarray) -> np.ndarray:
    """每手牌对对方范围的摊牌胜率（平手算一半），不计入和自己的牌冲突的对手牌。

    cards 是 0/1 矩阵，每手牌一行、52 张牌各一列，用来判断两手牌有没有共用同一张牌。
    """
    possible = rival_weights[None, :] * ((cards @ rival_cards.T) == 0)
    wins = (possible * (ranks[:, None] > rival_ranks[None, :])).sum(1)
    ties = (possible * (ranks[:, None] == rival_ranks[None, :])).sum(1)
    total = possible.sum(1)
    return np.divide(wins + ties / 2, total, out=np.zeros_like(total), where=total > 0)


def _card_matrix(hands: list[str]) -> np.ndarray:
    matrix = np.zeros((len(hands), 52))
    for row, hand in enumerate(hands):
        matrix[row, _CARD_INDEX[hand[:2]]] = matrix[row, _CARD_INDEX[hand[2:]]] = 1.0
    return matrix


@dataclass(frozen=True)
class RangeView:
    """一方的范围，以及模型需要的每手牌的数字。"""

    hands: list[str]
    weights: np.ndarray
    equity: np.ndarray  # 对另一方范围的摊牌胜率
    category: np.ndarray  # 牌型


class RangeEstimator:
    def __init__(self, policy: PreflopPolicy, floor: float = 0.05) -> None:
        """floor：翻牌前网络认为“这手牌几乎不会这么打”时，仍然保留的最低可能性。"""
        self._policy = policy
        self._floor = floor
        self._cache: dict[tuple[str, str, str], np.ndarray] = {}

    def _taken(self, line: str, position: str, kind: str) -> np.ndarray:
        """在 line 这个处境下，169 种起手牌各有多大可能做出 kind 这个动作。"""
        key = (line, position, kind)
        if key not in self._cache:
            spots = [preflop_spot(line, position, example) for _, example in _CLASSES]
            self._cache[key] = self._policy.kind_probabilities(spots)[kind]
        return self._cache[key]

    def preflop_weights(self, history: tuple[Action, ...], position: str, floor: float | np.ndarray) -> np.ndarray:
        """根据 position 这个玩家翻牌前的每一个动作，给 169 种起手牌打权重。

        floor 是“几乎不会这么打”的牌保留的最低可能性；可以是一个数，也可以每种起手牌各给一个。
        """
        weights = np.ones(len(_CLASSES))
        preflop = [a for a in history if a.street == "翻牌前"]
        for index, action in enumerate(preflop):
            if action.position != position:
                continue
            line = "/".join(
                f"{a.position}/{f'{a.to_bb}bb' if a.kind == 'raise' else a.kind}" for a in preflop[:index]
            )
            try:
                weights *= np.maximum(self._taken(line, position, action.kind), floor)
            except ValueError:
                continue  # 网络没法理解的行动序列，跳过这一步，不据此收窄
        return weights

    def estimate(self, spot: Spot) -> tuple[RangeView, RangeView, OpponentView, int] | None:
        """估计我和对手到河牌时的范围。返回（我的范围, 对手的范围, 对手, 我的牌在我范围里的序号）。

        只处理河牌上只剩一个对手的情况，其余返回 None。
        """
        rivals = [o for o in spot.opponents if not o.folded]
        if spot.street != "河牌" or len(rivals) != 1:
            return None
        rival = rivals[0]
        strengths = board_strengths(spot.board)
        mine = frozenset(spot.hero_cards)

        # 对手入池越多，他的范围越宽：把“几乎不会这么打”的最低可能性调高
        rival_floor = self._floor
        if rival.stats is not None and rival.stats.hands >= 30 and rival.stats.vpip is not None:
            rival_floor = min(0.6, self._floor + max(0.0, rival.stats.vpip - 0.25) * 1.5)

        def build(position: str, floor: float, exclude: frozenset) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray]:
            by_class = self.preflop_weights(spot.history, position, floor)
            hands, weights, ranks, categories = [], [], [], []
            for (name, _), weight in zip(_CLASSES, by_class):
                for combo in combos(name):
                    key = frozenset((combo[:2], combo[2:]))
                    if key not in strengths or key & exclude:
                        continue  # 和公共牌冲突，或者（对手的范围）和我手里的牌冲突
                    hands.append(combo); weights.append(weight)
                    ranks.append(strengths[key][1]); categories.append(strengths[key][2])
            weights = self._narrow(np.array(weights), np.array(ranks), spot.history, position)
            return hands, weights, np.array(ranks), np.array(categories)

        my_hands, my_weights, my_ranks, my_categories = build(spot.position, self._floor, frozenset())
        his_hands, his_weights, his_ranks, his_categories = build(rival.position, rival_floor, mine)
        if my_weights.sum() <= 0 or his_weights.sum() <= 0:
            return None

        my_cards, his_cards = _card_matrix(my_hands), _card_matrix(his_hands)
        my_view = RangeView(my_hands, my_weights,
                            showdown_equity(my_ranks, my_cards, his_ranks, his_cards, his_weights), my_categories)
        his_view = RangeView(his_hands, his_weights,
                             showdown_equity(his_ranks, his_cards, my_ranks, my_cards, my_weights), his_categories)
        my_index = next(i for i, h in enumerate(my_hands) if frozenset((h[:2], h[2:])) == mine)
        return my_view, his_view, rival, my_index

    @staticmethod
    def _narrow(weights: np.ndarray, ranks: np.ndarray, history: tuple[Action, ...], position: str) -> np.ndarray:
        """按这个玩家在翻牌和转牌做过的动作，去掉范围里的一部分。

            下过注或加过注  去掉最弱的四成（下注的人牌通常不差）
            只跟过注        去掉最弱的三成（太弱的牌会弃掉）
            一直过牌        去掉最强的两成（强牌通常会下注）
        “去掉”是把权重乘以 0.15，不是清零。
        """
        kinds = {a.kind for a in history if a.position == position and a.street in ("翻牌", "转牌")}
        if "raise" in kinds:
            low, high = 0.0, 0.4
        elif "call" in kinds:
            low, high = 0.0, 0.3
        elif "check" in kinds:
            low, high = 0.8, 1.0
        else:
            return weights
        order = np.argsort(ranks, kind="stable")  # 从弱到强
        place = np.empty(len(ranks))
        place[order] = np.arange(len(ranks)) / len(ranks)
        return np.where((place >= low) & (place < high), weights * _REMOVED, weights)


def is_in_position(position: str, rival_position: str) -> bool:
    """翻牌后我是不是后行动。"""
    return _POSTFLOP_ORDER.index(position) > _POSTFLOP_ORDER.index(rival_position)
