"""牌桌读数：模型从截图里读出的事实，以及由本地代码算出的牌桌状态。

分工：
    模型  只读画面上直接能看到的东西（牌、筹码数字、玩家和庄家按钮在图上的位置）
    代码  根据这些事实计算座位顺序、庄家是谁、位置名、BB 数、阶段

这样做是因为排顺序、找最近、做除法交给代码一定不会错，模型只要把字读对就行；
出错时也能分清是“读错了”还是“算错了”。
"""

import math
import re
from dataclasses import dataclass, replace

from ...jsonutil import extract_json_object
from .positions import position_of

_CARD = re.compile(r"[2-9TJQKA][shdc]")
_SUIT_SYMBOLS = {"♠": "s", "♥": "h", "♦": "d", "♣": "c"}
STREETS = {0: "翻牌前", 3: "翻牌", 4: "转牌", 5: "河牌"}


class ReadingError(Exception):
    """模型的读数格式不对，或者内容自相矛盾。"""


# ---------- 模型读出的事实 ----------


@dataclass(frozen=True)
class Seat:
    name: str
    stack: float | None  # 显示的筹码数字；显示“全押”等文字时为 None
    folded: bool
    dealer: bool  # 由本地代码根据庄家按钮的位置填写
    x: float  # 玩家名字在图上的位置，用来在本地排出顺时针顺序
    y: float


@dataclass(frozen=True)
class TableReading:
    """模型读出的事实。seats 已由本地代码排好：seats[0] 是我自己，其余按顺时针排列。"""

    hero_cards: tuple[str, ...]
    board: tuple[str, ...]
    pot: float | None
    stack_unit: str  # "bb" 或 "chips"
    big_blind: float | None
    seats: tuple[Seat, ...]


# ---------- 本地算出的牌桌状态：这就是交给决策层的参数 ----------


@dataclass(frozen=True)
class Opponent:
    name: str
    position: str
    stack_bb: float | None  # 后手筹码相当于多少个大盲；全押或读不到时为 None
    folded: bool


@dataclass(frozen=True)
class TableState:
    in_hand: bool  # 我手上有没有牌；没有时后面的参数不用看，也不用交给决策层
    hero_cards: tuple[str, ...]
    position: str
    players: int
    stack_bb: float | None  # 我的后手筹码相当于多少个大盲
    pot_bb: float | None  # 底池相当于多少个大盲
    street: str
    board: tuple[str, ...]  # 公共牌；翻牌前为空
    opponents: tuple[Opponent, ...]  # 从我的下家开始，按顺时针排列

    def to_dict(self) -> dict | None:
        """交给决策层的参数。手上没牌时返回 None，表示这一帧不需要决策。"""
        if not self.in_hand:
            return None
        data = {
            "hero_cards": list(self.hero_cards),
            "position": self.position,
            "players": self.players,
            "stack_bb": self.stack_bb,
            "pot_bb": self.pot_bb,
            "street": self.street,
        }
        if self.board:  # 翻牌前还没有公共牌，不显示这一项
            data["board"] = list(self.board)
        data["opponents"] = [
            {"name": o.name, "position": o.position, "stack_bb": o.stack_bb, "folded": o.folded}
            for o in self.opponents
        ]
        return data

    def describe(self) -> str:
        """一行摘要。手上没牌时就是“无”。"""
        if not self.in_hand:
            return "无"
        stack = f"{self.stack_bb:g} BB" if self.stack_bb is not None else "未知（可能已全押）"
        pot = f"{self.pot_bb:g} BB" if self.pot_bb is not None else "未知"
        text = (
            f"底牌 {' '.join(self.hero_cards)}，位置 {self.position}（{self.players} 人桌），"
            f"后手 {stack}，底池 {pot}，阶段 {self.street}"
        )
        if self.board:
            text += f"，公共牌 {' '.join(self.board)}"
        return text


# ---------- 解析和校验 ----------


def _card(value: object) -> str:
    """把一张牌整理成“点数 + 花色字母”的写法，例如 Th、Ac。"""
    text = str(value).strip()
    for symbol, letter in _SUIT_SYMBOLS.items():
        text = text.replace(symbol, letter)
    text = text.replace("10", "T")
    if len(text) == 2:
        text = text[0].upper() + text[1].lower()
    if not _CARD.fullmatch(text):
        raise ReadingError(f"看不懂这张牌：{value!r}")
    return text


def _number(value: object, what: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ReadingError(f"{what} 应该是数字：{value!r}")
    if isinstance(value, (int, float)):
        return float(value)
    # 容忍 "82,600" 或 "23.6 BB" 这样的写法
    cleaned = re.sub(r"[,\s]|BB", "", str(value), flags=re.IGNORECASE)
    try:
        return float(cleaned)
    except ValueError:
        raise ReadingError(f"{what} 应该是数字：{value!r}") from None


def _required_number(value: object, what: str) -> float:
    number = _number(value, what)
    if number is None:
        raise ReadingError(f"缺少 {what}")
    return number


def _clockwise_from_hero(seats: list[Seat]) -> tuple[Seat, ...]:
    """把座位排成“从我开始、顺时针”的顺序。

    模型自己排顺序时经常把方向搞反，所以只让它报每个座位在图上的位置，
    顺序由这里用几何关系算出来。我是画面最靠下的那个座位。
    """
    hero = max(seats, key=lambda seat: seat.y)
    center_x = sum(seat.x for seat in seats) / len(seats)
    center_y = sum(seat.y for seat in seats) / len(seats)

    def angle(seat: Seat) -> float:
        # 屏幕上 y 向下，所以角度增大的方向就是顺时针
        return math.atan2(seat.y - center_y, seat.x - center_x)

    start = angle(hero)
    return tuple(sorted(seats, key=lambda seat: (angle(seat) - start) % (2 * math.pi)))


def parse_reading(text: str) -> TableReading:
    """把模型的回答解析成读数，并检查有没有自相矛盾的地方。"""
    try:
        data = extract_json_object(text)
    except ValueError as e:
        raise ReadingError(str(e)) from e

    try:
        hero_cards = tuple(_card(c) for c in data["hero_cards"])
        board = tuple(_card(c) for c in data["board"])
        pot = _number(data.get("pot"), "pot")
        stack_unit = data["stack_unit"]
        big_blind = _number(data.get("big_blind"), "big_blind")
        seats = [
            Seat(
                name=str(s["name"]),
                stack=_number(s.get("stack"), "stack"),
                folded=s.get("folded") is True,
                dealer=False,  # 下面根据庄家按钮的位置来定
                x=_required_number(s["x"], "x"),
                y=_required_number(s["y"], "y"),
            )
            for s in data["seats"]
        ]
        button = data["dealer_button"]
        if button is None:
            raise ReadingError("没有找到庄家按钮")
        button_x = _required_number(button["x"], "dealer_button.x")
        button_y = _required_number(button["y"], "dealer_button.y")
    except (KeyError, TypeError) as e:
        raise ReadingError(f"读数缺少字段或类型不对（{e!r}）：{text!r}") from e

    # 下面是合理性检查：读错牌时宁可报错不行动，也不要带着错误信息往下走
    if len(hero_cards) not in (0, 2):
        raise ReadingError(f"底牌应该是 0 张或 2 张，读到 {len(hero_cards)} 张")
    if len(board) not in STREETS:
        raise ReadingError(f"公共牌应该是 0、3、4 或 5 张，读到 {len(board)} 张")
    all_cards = hero_cards + board
    if len(set(all_cards)) != len(all_cards):
        raise ReadingError(f"同一张牌出现了两次：{all_cards}")
    if stack_unit not in ("bb", "chips"):
        raise ReadingError(f"stack_unit 应该是 bb 或 chips：{stack_unit!r}")
    if not 2 <= len(seats) <= 10:
        raise ReadingError(f"玩家应该有 2 到 10 人，读到 {len(seats)} 人")
    for what, value in [("底池", pot)] + [(f"{seat.name} 的筹码", seat.stack) for seat in seats]:
        if value is not None and value < 0:
            raise ReadingError(f"{what}不能是负数：{value}")

    # 庄家是离庄家按钮最近的那个玩家。“谁离得最近”是几何问题，交给代码算
    nearest = min(seats, key=lambda seat: math.dist((seat.x, seat.y), (button_x, button_y)))
    seats = [replace(seat, dealer=seat is nearest) for seat in seats]

    return TableReading(hero_cards, board, pot, stack_unit, big_blind, _clockwise_from_hero(seats))


# ---------- 从读数计算牌桌状态 ----------


def derive(reading: TableReading) -> TableState:
    """根据读数计算位置、BB 数、阶段等，得到交给决策层的牌桌状态。"""
    players = len(reading.seats)
    dealer = next(i for i, seat in enumerate(reading.seats) if seat.dealer)

    def to_bb(amount: float | None) -> float | None:
        """把画面上的数字换算成大盲数。"""
        if amount is None:
            return None
        if reading.stack_unit == "bb":
            return amount
        if reading.big_blind:
            return round(amount / reading.big_blind, 1)
        return None  # 显示的是筹码数，但没读到大盲金额

    return TableState(
        in_hand=bool(reading.hero_cards),
        hero_cards=reading.hero_cards,
        position=position_of(0, dealer, players),
        players=players,
        stack_bb=to_bb(reading.seats[0].stack),
        pot_bb=to_bb(reading.pot),
        street=STREETS[len(reading.board)],
        board=reading.board,
        opponents=tuple(
            Opponent(
                name=seat.name,
                position=position_of(i, dealer, players),
                stack_bb=to_bb(seat.stack),
                folded=seat.folded,
            )
            for i, seat in enumerate(reading.seats)
            if i > 0
        ),
    )
