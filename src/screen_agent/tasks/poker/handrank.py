"""起手牌强度：给每种起手牌打分，再换算成“排在前百分之几”。

打分用的是 Chen 公式，一个公开的简易算法。它不是求解器算出的 GTO 范围，
只是一个便宜、确定、够用的起手牌排序，用来搭基线策略。
"""

import math
from functools import lru_cache

_RANKS = "23456789TJQKA"
_POINTS = {"A": 10, "K": 8, "Q": 7, "J": 6, "T": 5, "9": 4.5, "8": 4,
           "7": 3.5, "6": 3, "5": 2.5, "4": 2, "3": 1.5, "2": 1}
_GAP_PENALTY = {0: 0, 1: 1, 2: 2, 3: 4}


def _score(high: str, low: str, suited: bool) -> int:
    score = _POINTS[high]
    if high == low:
        return math.ceil(max(score * 2, 5))  # 对子：分数翻倍，最少 5 分
    if suited:
        score += 2
    gap = _RANKS.index(high) - _RANKS.index(low) - 1
    score -= _GAP_PENALTY.get(gap, 5)
    if gap <= 1 and _RANKS.index(high) < _RANKS.index("Q"):
        score += 1  # 两张都小于 Q 的连牌或隔一张，容易成顺子，加 1 分
    return math.ceil(score)  # 半分向上取整


@lru_cache(maxsize=None)
def _percentiles() -> dict[tuple[str, str, bool], float]:
    """每种起手牌 -> 比它强的牌占所有 1326 种两张牌组合的比例。"""
    hands = []  # (分数, 组合数, 牌型)
    for i, high in enumerate(_RANKS):
        hands.append((_score(high, high, False), 6, (high, high, False)))
        for low in _RANKS[:i]:
            hands.append((_score(high, low, True), 4, (high, low, True)))
            hands.append((_score(high, low, False), 12, (high, low, False)))
    total = sum(combos for _, combos, _ in hands)
    return {
        hand: sum(c for s, c, _ in hands if s > score) / total
        for score, _, hand in hands
    }


def hand_percentile(card1: str, card2: str) -> float:
    """这手牌排在前百分之几：0 是最强（AA），越大越弱。牌的写法如 "As"、"Td"。"""
    high, low = sorted((card1[0], card2[0]), key=_RANKS.index, reverse=True)
    suited = card1[1] == card2[1] and high != low
    return _percentiles()[(high, low, suited)]
