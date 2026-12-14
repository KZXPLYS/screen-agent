"""胜率计算：我的牌对若干个随机手牌的对手，摊牌时能赢多少。

做法是蒙特卡洛模拟：随机发出对手的牌和剩下的公共牌，重复很多次，统计我赢的比例。
对手的牌当作完全随机，没有考虑“他下注了所以牌应该不差”，所以结果偏乐观，
策略里用它时要留余量。
"""

import random
from functools import lru_cache

from pokerkit import Card, Deck, StandardHighHand

_DECK = {repr(card): card for card in Deck.STANDARD}


@lru_cache(maxsize=200_000)
def equity(hero_cards: tuple[str, str], board: tuple[str, ...], opponents: int, samples: int = 120) -> float:
    """返回 0 到 1 之间的胜率，平分底池按份额算。

    同样的输入总是得到同样的结果（随机数种子由输入决定），所以可以缓存，对战也能重放。
    """
    known = set(hero_cards) | set(board)
    rest = [card for name, card in _DECK.items() if name not in known]
    hero = [_DECK[c] for c in hero_cards]
    shown = [_DECK[c] for c in board]
    missing = 5 - len(shown)
    rng = random.Random(f"{hero_cards}{board}{opponents}")

    total = 0.0
    for _ in range(samples):
        drawn = rng.sample(rest, missing + 2 * opponents)
        full_board = shown + drawn[:missing]
        mine = StandardHighHand.from_game(hero, full_board)
        best_rival = max(
            StandardHighHand.from_game(drawn[missing + 2 * i : missing + 2 * i + 2], full_board)
            for i in range(opponents)
        )
        if mine > best_rival:
            total += 1
        elif mine == best_rival:
            total += 0.5  # 平分时粗略按一半算
    return total / samples
