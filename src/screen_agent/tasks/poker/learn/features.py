"""把翻牌前的局面（Spot）编码成一串固定长度的数字，作为网络的输入。

训练和实战都走这一个函数，所以模型在两边看到的输入完全一致。
目前只支持 6 人桌。
"""

import math

from ..spot import Spot

RANKS = "23456789TJQKA"
POSITIONS = ["UTG", "HJ", "CO", "BTN", "SB", "BB"]
KINDS = ["fold", "check", "call", "raise"]  # 网络第一个输出：做哪一类动作


def _one_hot(index: int | None, size: int) -> list[float]:
    return [1.0 if i == index else 0.0 for i in range(size)]


def _scaled(amount_bb: float, cap_bb: float) -> float:
    """把金额压到 0 到 1 之间。用对数是因为 1 和 3 个大盲的差别，比 51 和 53 的差别重要得多。"""
    return math.log1p(amount_bb) / math.log1p(cap_bb)


def _position_index(position: str) -> int:
    if position not in POSITIONS:
        raise ValueError(f"目前只支持 6 人桌的位置，遇到了 {position!r}")
    return POSITIONS.index(position)


PREFLOP_FEATURES = (
    [f"大牌点数={r}" for r in RANKS]
    + [f"小牌点数={r}" for r in RANKS]
    + ["同花", "对子", "两张牌的点数差"]
    + [f"我的位置={p}" for p in POSITIONS]
    + ["要跟多少", "我已下注", "底池", "当前注额", "加注次数", "最后一次加注后的跟注人数",
       "还没弃牌的对手数", "还没行动的对手数", "不能加注", "我之前加过注", "可以过牌"]
    + [f"最后加注的人={p}" for p in POSITIONS]
    + [f"第一个加注的人={p}" for p in POSITIONS]
)


def encode_preflop(spot: Spot) -> list[float]:
    card1, card2 = spot.hero_cards
    high, low = sorted((RANKS.index(card1[0]), RANKS.index(card2[0])), reverse=True)
    pair = high == low

    raises = spot.raises()
    after_last_raise = spot.history[spot.history.index(raises[-1]) + 1 :] if raises else spot.history
    alive = [o for o in spot.opponents if not o.folded]
    acted = {action.position for action in spot.history}

    features = (
        _one_hot(high, 13)
        + _one_hot(low, 13)
        + [float(card1[1] == card2[1] and not pair), float(pair), (high - low) / 12]
        + _one_hot(_position_index(spot.position), 6)
        + [
            _scaled(spot.to_call_bb, 100),
            _scaled(spot.bet_bb, 100),
            _scaled(spot.pot_bb, 600),
            _scaled(spot.bet_bb + spot.to_call_bb, 100),
            len(raises) / 5,
            sum(action.kind == "call" for action in after_last_raise) / 5,
            len(alive) / 5,
            sum(o.position not in acted for o in alive) / 5,
            float(spot.min_raise_to_bb is None),
            float(any(a.position == spot.position and a.kind == "raise" for a in spot.history)),
            float(spot.to_call_bb == 0),
        ]
        + _one_hot(_position_index(raises[-1].position) if raises else None, 6)
        + _one_hot(_position_index(raises[0].position) if raises else None, 6)
    )
    assert len(features) == len(PREFLOP_FEATURES)
    return features


def legal_kinds(spot: Spot) -> list[bool]:
    """按规则，每一类动作现在能不能做。顺序和 KINDS 一致。"""
    can_check = spot.to_call_bb == 0
    return [not can_check, can_check, not can_check, spot.min_raise_to_bb is not None]
