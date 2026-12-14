"""决策层的输入和输出。

    Spot  一个轮到我做决定的局面：我的牌、位置、筹码、底池、要跟多少、对手情况、行动记录
    Move  我的决定：弃牌、过牌、跟注，或加注到多少

所有策略（规则、大模型）都只认这两样东西，所以同一个策略既能在模拟器里跑，
以后也能接在读牌层后面用。金额一律以大盲为单位。
"""

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class Rate:
    """一项频率统计：做了的次数除以有机会做的次数。"""

    value: float | None = None  # 还没有机会时为 None
    chances: int = 0  # 有过多少次机会，用来判断这个数字可不可信


@dataclass(frozen=True)
class StreetStats:
    """一条街上的打法倾向。"""

    aggression: Rate = Rate()  # 轮到他行动时，下注或加注的比例
    fold_to_bet: Rate = Rate()  # 面对下注或加注时，弃牌的比例
    open_bet: Rate = Rate()  # 这条街还没人下注、轮到他时，下注的比例
    bet_initiative: Rate = Rate()  # 同上，但只算“他是上一个下注或加注的人”（有主动权）的时候


@dataclass(frozen=True)
class PlayerStats:
    """一个玩家的历史统计。某一项还没有样本时为 None。

    前七项是翻牌前的统计；后面是翻牌后的统计，对应扑克软件 HUD 上常见的几项。
    """

    hands: int
    vpip: float | None  # 翻牌前主动入池的比例
    pfr: float | None  # 翻牌前加注的比例
    three_bet: float | None  # 面对别人的加注时再加注（3bet）的比例
    three_bet_chances: int  # 有过多少次 3bet 的机会，用来判断统计可不可信
    ats: float | None  # 在 CO、BTN、SB 位，前面都弃牌时加注偷盲的比例
    ats_chances: int

    cbet: Rate = Rate()  # CB：作为翻牌前最后加注的人，在翻牌圈没人下注时下注的比例
    fold_to_cbet: Rate = Rate()  # FCB：面对持续下注时弃牌的比例
    call_cbet: Rate = Rate()  # CCB：面对持续下注时跟注的比例
    raise_cbet: Rate = Rate()  # RCB：面对持续下注时加注的比例
    wtsd: Rate = Rate()  # WT：看到翻牌后，打到摊牌的比例
    wsd: Rate = Rate()  # WSD：摊牌时赢（或平分）的比例
    aggression: Rate = Rate()  # 翻牌后三条街合计的攻击频率
    flop: StreetStats = StreetStats()
    turn: StreetStats = StreetStats()
    river: StreetStats = StreetStats()
    # 下面几项是求解器的对手模型需要的，三条街合在一起算
    lead: Rate = Rate()  # 没有主动权、有主动权的人还没过牌时，抢先下注的比例
    stab: Rate = Rate()  # 没有主动权、有主动权的人已经过牌（或上一条街没人下注）时，下注的比例
    raise_vs_bet: Rate = Rate()  # 面对下注或加注时，再加注的比例
    bet_size_pct: float | None = None  # 下注时平均下多大，占底池的百分比
    bet_size_count: int = 0  # 上一项是多少次下注的平均


@dataclass(frozen=True)
class OpponentView:
    name: str
    position: str
    stack_bb: float  # 后手
    bet_bb: float  # 这条街已经下注的数量
    folded: bool
    stats: PlayerStats | None  # 没有接入统计时为 None


@dataclass(frozen=True)
class Action:
    """这手牌里已经发生的一次行动。"""

    street: str
    name: str
    position: str
    kind: str  # fold、check、call、raise
    to_bb: float  # 加注或跟注后，这个玩家在这条街的下注总额


@dataclass(frozen=True)
class Spot:
    hero_cards: tuple[str, str]
    board: tuple[str, ...]
    street: str
    position: str
    players: int
    stack_bb: float  # 我的后手
    bet_bb: float  # 我这条街已经下注的数量
    pot_bb: float  # 底池，包含这条街所有人已经下的注
    to_call_bb: float  # 跟注还要补多少；0 表示可以过牌
    min_raise_to_bb: float | None  # 最小加注到多少；None 表示不能加注
    max_raise_to_bb: float | None  # 最大加注到多少，也就是全押
    opponents: tuple[OpponentView, ...]  # 从我的下家开始，顺时针
    history: tuple[Action, ...]  # 这手牌到目前为止的所有行动

    def raises(self) -> list[Action]:
        """这条街到目前为止的加注，按先后顺序。"""
        return [a for a in self.history if a.street == self.street and a.kind == "raise"]

    def opponent(self, name: str) -> OpponentView | None:
        return next((o for o in self.opponents if o.name == name), None)

    def active_opponents(self) -> int:
        return sum(not o.folded for o in self.opponents)


@dataclass(frozen=True)
class Move:
    kind: str  # fold、check、call、raise
    raise_to_bb: float | None = None
    reason: str = ""


class Strategy(Protocol):
    name: str

    def decide(self, spot: Spot) -> Move: ...
