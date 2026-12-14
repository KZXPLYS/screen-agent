"""读取 PokerBench 数据集，把每一行还原成我们自己的“局面”（Spot）和求解器给的答案。

这样训练和实战用的是同一种输入格式：训练时局面来自数据集，
实战时局面来自模拟器或读牌层，模型看到的东西完全一样。

数据集的设定：6 人桌，每人 100 个大盲，小盲 0.5、大盲 1。
"""

import csv
from dataclasses import dataclass
from pathlib import Path

from ..spot import Action, OpponentView, Spot

STACK = 100.0
# 翻牌前的行动顺序；也是座位的顺时针顺序
ORDER = ["UTG", "HJ", "CO", "BTN", "SB", "BB"]


@dataclass(frozen=True)
class Example:
    spot: Spot
    kind: str  # 求解器的答案：fold、check、call、raise
    raise_to_bb: float | None  # 答案是加注时，加注到多少
    key: tuple[str, str, str]  # (行动序列, 位置, 起手牌种类)，用来判断某个局面训练时见没见过


def hand_class(card1: str, card2: str) -> str:
    """把两张具体的牌归成 169 种起手牌之一：KdKc -> KK，AhQd -> AQo，Kc5c -> K5s。"""
    ranks = "23456789TJQKA"
    high, low = sorted((card1[0], card2[0]), key=ranks.index, reverse=True)
    if high == low:
        return high + low
    return high + low + ("s" if card1[1] == card2[1] else "o")


def _parse_decision(text: str) -> tuple[str, float | None]:
    text = text.strip().lower()
    if text in ("fold", "check", "call"):
        return text, None
    if text == "allin":
        return "raise", STACK
    if text.endswith("bb"):
        return "raise", float(text[:-2])
    raise ValueError(f"看不懂的答案：{text!r}")


def preflop_spot(prev_line: str, hero_pos: str, holding: str) -> Spot:
    """按行动序列把这手牌重放一遍，得到轮到 hero 时的局面。

    prev_line 形如 "UTG/2.0bb/BTN/call/SB/13.0bb/BB/allin/UTG/fold/BTN/fold"：
    位置和动作交替出现，"2.0bb" 表示加注到 2 个大盲。没有被提到、而行动已经越过的玩家算作弃牌。
    """
    bets = dict.fromkeys(ORDER, 0.0)
    bets["SB"], bets["BB"] = 0.5, 1.0
    folded: set[str] = set()
    history: list[Action] = []
    current = 1.0  # 当前要跟到的注额
    last_raise = 1.0  # 上一次加注比之前多了多少，决定最小加注额
    pointer = 0  # 下一个该行动的人在 ORDER 里的下标

    def advance_to(position: str) -> None:
        """把行动推进到 position；途中被越过、还欠着注的玩家算作弃牌。"""
        nonlocal pointer
        for _ in range(len(ORDER)):
            skipped = ORDER[pointer]
            if skipped == position:
                return
            if skipped not in folded and bets[skipped] < min(current, STACK):
                folded.add(skipped)
            pointer = (pointer + 1) % len(ORDER)

    tokens = [t for t in prev_line.split("/") if t]
    if len(tokens) % 2:
        raise ValueError(f"行动序列的格式不对：{prev_line!r}")
    for position, act in zip(tokens[::2], tokens[1::2]):
        advance_to(position)
        if act == "fold":
            folded.add(position)
            kind = "fold"
        elif act == "check":
            kind = "check"
        elif act == "call":
            bets[position] = min(current, STACK)
            kind = "call"
        else:
            to = STACK if act == "allin" else float(act.removesuffix("bb"))
            last_raise = max(to - current, last_raise)
            bets[position] = current = to
            kind = "raise"
        history.append(Action("翻牌前", position, position, kind, bets[position]))
        pointer = (ORDER.index(position) + 1) % len(ORDER)
    advance_to(hero_pos)
    if hero_pos in folded:
        raise ValueError(f"重放后 {hero_pos} 已经弃牌：{prev_line!r}")

    stack = STACK - bets[hero_pos]
    to_call = min(current - bets[hero_pos], stack)
    can_raise = current < STACK and stack > to_call
    seat = ORDER.index(hero_pos)
    return Spot(
        hero_cards=(holding[:2], holding[2:]),
        board=(),
        street="翻牌前",
        position=hero_pos,
        players=len(ORDER),
        stack_bb=stack,
        bet_bb=bets[hero_pos],
        pot_bb=sum(bets.values()),
        to_call_bb=to_call,
        min_raise_to_bb=min(current + last_raise, STACK) if can_raise else None,
        max_raise_to_bb=STACK if can_raise else None,
        opponents=tuple(
            OpponentView(p, p, STACK - bets[p], bets[p], p in folded, None)
            for p in (ORDER[(seat + k) % len(ORDER)] for k in range(1, len(ORDER)))
        ),
        history=tuple(history),
    )


def load_preflop(path: Path) -> list[Example]:
    """读取翻牌前的表格文件。重放出的底池和表格里记录的底池对不上时会报错。"""
    examples = []
    with open(path, newline="", encoding="utf-8") as f:
        for number, row in enumerate(csv.DictReader(f), start=2):
            line, position, holding = row["prev_line"], row["hero_pos"], row["hero_holding"]
            spot = preflop_spot(line, position, holding)
            difference = spot.pot_bb - float(row["pot_size"])
            # 已知的数据问题：小盲平跟（SB/call）开头的局面，表格里的底池统一少记了 1 个大盲
            known_quirk = line.startswith("SB/call") and abs(difference - 1.0) < 0.01
            if abs(difference) > 0.01 and not known_quirk:
                raise ValueError(
                    f"{path.name} 第 {number} 行：重放出的底池 {spot.pot_bb} 和表格里的 {row['pot_size']} 对不上"
                )
            kind, raise_to = _parse_decision(row["correct_decision"])
            examples.append(Example(spot, kind, raise_to, (line, position, hand_class(*spot.hero_cards))))
    return examples
