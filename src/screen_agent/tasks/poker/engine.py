"""模拟器：在本地打一手无限注德州扑克。

发牌、下注规则、边池和结算都交给开源引擎 pokerkit，这里只负责三件事：
把引擎的状态整理成策略看得懂的局面（Spot），把策略的决定（Move）交给引擎执行，
以及把每一步行动记下来。
"""

import random
from dataclasses import dataclass

from pokerkit import Automation, Mode, NoLimitTexasHoldem

from .positions import position_of
from .reading import STREETS
from .spot import Action, Move, OpponentView, Spot, Strategy
from .stats import StatsTracker

_BB = 100  # 引擎里用整数筹码，1 个大盲 = 100
_STREET_NAMES = list(STREETS.values())  # 翻牌前、翻牌、转牌、河牌

# 除了玩家的决定以外，其余步骤（下盲注、发牌、收注、摊牌、分池）全部让引擎自动完成
_AUTOMATIONS = (
    Automation.ANTE_POSTING,
    Automation.BET_COLLECTION,
    Automation.BLIND_OR_STRADDLE_POSTING,
    Automation.CARD_BURNING,
    Automation.HOLE_DEALING,
    Automation.BOARD_DEALING,
    Automation.RUNOUT_COUNT_SELECTION,
    Automation.HOLE_CARDS_SHOWING_OR_MUCKING,
    Automation.HAND_KILLING,
    Automation.CHIPS_PUSHING,
    Automation.CHIPS_PULLING,
)


@dataclass(frozen=True)
class Player:
    name: str
    strategy: Strategy


@dataclass(frozen=True)
class HandResult:
    payoffs_bb: list[float]  # 每个座位这手牌的输赢，单位大盲
    history: list[Action]
    illegal_moves: int  # 策略给出了不合规的动作、被自动改正的次数
    showdown: dict[str, bool]  # 打到摊牌的玩家 -> 是否赢了（平分也算）；没有摊牌时为空


def play_hand(
    players: list[Player],
    button: int,
    seed: int,
    stats: StatsTracker | None = None,
    stack_bb: int = 100,
    stacks_bb: list[float] | None = None,
) -> HandResult:
    """打一手牌。每手牌开始时所有人的筹码都重置为 stack_bb 个大盲。

    button 是庄家的座位号。同一个 seed 发出的牌完全相同，方便让不同策略打同一批牌来对比。
    stacks_bb 给了的话，每个座位用各自的筹码（按座位号排列），不再用 stack_bb。
    """
    count = len(players)
    if not 3 <= count <= 9:
        raise ValueError("模拟器支持 3 到 9 人桌")
    if stacks_bb is not None and len(stacks_bb) != count:
        raise ValueError("stacks_bb 要给每个座位一个数")

    # 引擎里 0 号是小盲、1 号是大盲、最后一个是庄家；换算成我们的座位号
    seat_of = [(button + 1 + i) % count for i in range(count)]
    starting = stack_bb * _BB if stacks_bb is None else tuple(round(stacks_bb[seat] * _BB) for seat in seat_of)
    random.seed(seed)  # 引擎洗牌用的是全局随机数，固定种子才能重放
    state = NoLimitTexasHoldem.create_state(
        _AUTOMATIONS, True, 0, (_BB // 2, _BB), _BB, starting, count, mode=Mode.CASH_GAME
    )
    index_of = {seat: i for i, seat in enumerate(seat_of)}
    positions = [position_of(seat, button, count) for seat in range(count)]
    known = {p.name: stats.get(p.name) for p in players} if stats else {}

    history: list[Action] = []
    illegal = 0

    while state.status and state.actor_index is not None:
        i = state.actor_index
        seat = seat_of[i]
        street = _STREET_NAMES[state.street_index]
        can_raise = state.can_complete_bet_or_raise_to()

        spot = Spot(
            hero_cards=tuple(repr(card) for card in state.hole_cards[i]),
            board=tuple(repr(card) for card in state.get_board_cards(0)),
            street=street,
            position=positions[seat],
            players=count,
            stack_bb=state.stacks[i] / _BB,
            bet_bb=state.bets[i] / _BB,
            pot_bb=state.total_pot_amount / _BB,
            to_call_bb=state.checking_or_calling_amount / _BB,
            min_raise_to_bb=state.min_completion_betting_or_raising_to_amount / _BB if can_raise else None,
            max_raise_to_bb=state.max_completion_betting_or_raising_to_amount / _BB if can_raise else None,
            opponents=tuple(
                OpponentView(
                    name=players[s].name,
                    position=positions[s],
                    stack_bb=state.stacks[index_of[s]] / _BB,
                    bet_bb=state.bets[index_of[s]] / _BB,
                    folded=not state.statuses[index_of[s]],
                    stats=known.get(players[s].name),
                )
                for s in ((seat + k) % count for k in range(1, count))
            ),
            history=tuple(history),
        )

        move = players[seat].strategy.decide(spot)
        kind, to_bb, fixed = _apply(state, spot, move)
        illegal += fixed
        history.append(Action(street, players[seat].name, positions[seat], kind, to_bb))

    payoffs = [0.0] * count
    for i, seat in enumerate(seat_of):
        payoffs[seat] = state.payoffs[i] / _BB

    # 没弃牌的人不止一个，说明这手牌打到了摊牌（包括提前全押后发完公共牌的情况）
    folded = {action.name for action in history if action.kind == "fold"}
    remaining = [seat for seat in range(count) if players[seat].name not in folded]
    showdown = {players[seat].name: payoffs[seat] >= 0 for seat in remaining} if len(remaining) > 1 else {}

    if stats:
        stats.record([p.name for p in players], history, showdown)
    return HandResult(payoffs, history, illegal, showdown)


def _apply(state, spot: Spot, move: Move) -> tuple[str, float, bool]:
    """执行策略的决定，返回（实际执行的动作，执行后我这条街的下注总额，是否改正过）。

    不合规的动作改成最接近的合规动作：能过牌时不弃牌；不能加注时改成跟注；
    加注额超出范围时拉回范围内。
    """
    fixed = False

    if move.kind == "raise":
        if spot.min_raise_to_bb is None or move.raise_to_bb is None:
            fixed = True  # 不能加注，或者没给加注额：按跟注处理
        else:
            to = min(max(move.raise_to_bb, spot.min_raise_to_bb), spot.max_raise_to_bb)
            fixed = abs(to - move.raise_to_bb) > 1e-9
            chips = round(to * _BB)
            state.complete_bet_or_raise_to(chips)
            return "raise", chips / _BB, fixed
    elif move.kind == "fold":
        if spot.to_call_bb > 0:
            state.fold()
            return "fold", spot.bet_bb, False
        fixed = True  # 可以免费过牌时不弃牌
    elif move.kind not in ("check", "call"):
        fixed = True  # 不认识的动作：按过牌或跟注处理

    state.check_or_call()
    if spot.to_call_bb > 0:
        return "call", spot.bet_bb + min(spot.to_call_bb, spot.stack_bb), fixed
    return "check", spot.bet_bb, fixed
