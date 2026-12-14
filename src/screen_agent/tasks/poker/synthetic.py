"""随机生成牌桌图，用来测试读牌准确率。

图是程序画的，所以每张图的正确答案（位置、BB 数、阶段）都是已知的，
可以自动判断模型读得对不对，不需要人工核对。
"""

import math
import random
from dataclasses import dataclass
from functools import lru_cache

from PIL import Image, ImageDraw, ImageFont

from .positions import position_of
from .reading import STREETS, Opponent, TableState

WIDTH, HEIGHT = 1360, 920
_CX, _CY = 680, 470  # 牌桌中心
_TABLE_A, _TABLE_B = 500, 270  # 牌桌椭圆的半轴
_SEAT_A, _SEAT_B = 560, 330  # 座位所在椭圆的半轴

_NAMES = [
    "Mango77", "river_cat", "ZhaoLei", "TiltKing", "Dolphin", "PocketJ",
    "北风", "NitBot", "Lucky8", "AceHunter", "慢打", "QQmore",
]
_SUIT_SYMBOL = {"s": "♠", "h": "♥", "d": "♦", "c": "♣"}

# 几种桌面样式：(背景, 桌面, 桌边, 牌背)。换样式是为了让测试图不那么单一
_THEMES = [
    ("#22252b", "#2f7a3d", "#4a2c20", "#b83232"),  # 绿色桌面，红色牌背
    ("#1b1f2a", "#27508a", "#1c2740", "#2a8a7a"),  # 蓝色桌面，青色牌背
    ("#2a2224", "#7a2f3d", "#3a1c20", "#3a4ab8"),  # 红色桌面，蓝色牌背
    ("#202020", "#4a4a52", "#161616", "#a06a1e"),  # 灰色桌面，棕色牌背
]


@dataclass(frozen=True)
class SeatSpec:
    name: str
    stack_bb: float
    folded: bool
    all_in: bool


@dataclass(frozen=True)
class TableSpec:
    """一张牌桌的完整描述。seats[0] 是我自己，其余按顺时针排列。"""

    seats: tuple[SeatSpec, ...]
    dealer: int
    hero_cards: tuple[str, ...]
    board: tuple[str, ...]
    unit: str  # "bb"：筹码以大盲为单位显示；"chips"：显示筹码数
    big_blind: int
    pot_bb: float
    theme: int

    def truth(self) -> TableState:
        """这张牌桌的正确答案。"""
        hero, players = self.seats[0], len(self.seats)
        return TableState(
            in_hand=bool(self.hero_cards),
            hero_cards=self.hero_cards,
            position=position_of(0, self.dealer, players),
            players=players,
            stack_bb=None if hero.all_in else hero.stack_bb,
            pot_bb=self.pot_bb,
            street=STREETS[len(self.board)],
            board=self.board,
            opponents=tuple(
                Opponent(
                    name=seat.name,
                    position=position_of(i, self.dealer, players),
                    stack_bb=None if seat.all_in else seat.stack_bb,
                    folded=seat.folded,
                )
                for i, seat in enumerate(self.seats)
                if i > 0
            ),
        )


def random_table(rng: random.Random) -> TableSpec:
    players = rng.randint(2, 9)
    deck = [rank + suit for rank in "23456789TJQKA" for suit in "shdc"]
    rng.shuffle(deck)

    hero_in = rng.random() > 0.2  # 约五分之一的图里我已经弃牌，手上没牌
    hero_cards = (deck.pop(), deck.pop()) if hero_in else ()
    board = tuple(deck.pop() for _ in range(rng.choice([0, 0, 3, 3, 4, 5])))

    names = rng.sample(_NAMES, players - 1)
    seats = []
    for i in range(players):
        folded = (not hero_in) if i == 0 else rng.random() < 0.3
        seats.append(
            SeatSpec(
                name="Hero" if i == 0 else names[i - 1],
                stack_bb=round(rng.uniform(3, 80), 1),
                folded=folded,
                all_in=not folded and rng.random() < 0.1,
            )
        )
    if all(seat.folded for seat in seats[1:]):  # 至少留一个对手没弃牌
        first = seats[1]
        seats[1] = SeatSpec(first.name, first.stack_bb, folded=False, all_in=False)

    return TableSpec(
        seats=tuple(seats),
        dealer=rng.randrange(players),
        hero_cards=hero_cards,
        board=board,
        unit=rng.choice(["bb", "bb", "chips"]),
        big_blind=rng.choice([200, 1000, 3500, 10000]),
        pot_bb=round(rng.uniform(1.5, 60), 1),
        theme=rng.randrange(len(_THEMES)),
    )


@lru_cache
def _font(name: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(name, size)


def _text_font(size: int) -> ImageFont.FreeTypeFont:
    return _font("msyh.ttc", size)


def _amount(spec: TableSpec, bb: float) -> str:
    """把以大盲为单位的数量写成画面上显示的文字。"""
    if spec.unit == "bb":
        return f"{bb:g} BB"
    return f"{round(bb * spec.big_blind):,}"


def _toward_center(i: int, players: int, fraction: float) -> tuple[float, float]:
    """从牌桌中心指向第 i 个座位的方向上，走到 fraction 比例处的点。"""
    # 屏幕上 y 向下，角度增大就是顺时针：底部 -> 左 -> 上 -> 右
    angle = math.radians(90 + i * 360 / players)
    return (
        _CX + fraction * _SEAT_A * math.cos(angle),
        _CY + fraction * _SEAT_B * math.sin(angle),
    )


def seat_position(i: int, players: int) -> tuple[float, float]:
    """第 i 个座位的名字画在图上的什么位置。"""
    return _toward_center(i, players, 1.0)


def dealer_button_position(spec: TableSpec) -> tuple[float, float]:
    """庄家按钮画在图上的什么位置：在庄家面前。"""
    players = len(spec.seats)
    if spec.dealer == 0:
        # 我自己的按钮放在底牌左边，避免被牌挡住
        x, y = seat_position(0, players)
        return x - 135, y - 60
    return _toward_center(spec.dealer, players, 0.78)


def _draw_card(draw: ImageDraw.ImageDraw, card: str, left: float, top: float, w: int, h: int) -> None:
    draw.rounded_rectangle((left, top, left + w, top + h), radius=8, fill="white", outline="#888888")
    color = "#d01818" if card[1] in "hd" else "#111111"
    rank = "10" if card[0] == "T" else card[0]
    draw.text((left + w / 2, top + h * 0.32), rank, font=_text_font(int(h * 0.36)), fill=color, anchor="mm")
    draw.text((left + w / 2, top + h * 0.72), _SUIT_SYMBOL[card[1]],
              font=_font("seguisym.ttf", int(h * 0.36)), fill=color, anchor="mm")


def draw_table(spec: TableSpec) -> Image.Image:
    background, felt, rail, card_back = _THEMES[spec.theme]
    image = Image.new("RGB", (WIDTH, HEIGHT), background)
    draw = ImageDraw.Draw(image)
    players = len(spec.seats)

    draw.ellipse((_CX - _TABLE_A, _CY - _TABLE_B, _CX + _TABLE_A, _CY + _TABLE_B),
                 fill=felt, outline=rail, width=16)
    draw.text((20, 16), f"级别 12    盲注 {spec.big_blind // 2:,} / {spec.big_blind:,}",
              font=_text_font(20), fill="#cfd6e0")

    # 公共牌和底池
    board_w, gap = 64, 10
    left = _CX - (len(spec.board) * board_w + (len(spec.board) - 1) * gap) / 2
    for k, card in enumerate(spec.board):
        _draw_card(draw, card, left + k * (board_w + gap), _CY - 75, board_w, 90)
    draw.text((_CX, _CY - 110), f"底池：{_amount(spec, spec.pot_bb)}", font=_text_font(22), fill="#ffd34d", anchor="mm")

    # 盲注：翻牌前，小盲和大盲面前各有一个下注
    if not spec.board:
        small = spec.dealer if players == 2 else (spec.dealer + 1) % players
        big = (small + 1) % players
        for seat, bb in ((small, 0.5), (big, 1)):
            x, y = _toward_center(seat, players, 0.45)
            draw.ellipse((x - 52, y - 9, x - 34, y + 9), fill="#e8a020", outline="#7a5200")
            draw.text((x - 26, y), _amount(spec, bb), font=_text_font(18), fill="white", anchor="lm")

    for i, seat in enumerate(spec.seats):
        x, y = _toward_center(i, players, 1.0)

        # 牌：我自己的牌正面朝上，别人的是牌背；弃牌的人没有牌
        if i == 0:
            for k, card in enumerate(spec.hero_cards):
                _draw_card(draw, card, x - 84 + k * 88, y - 152, 80, 110)
        elif not seat.folded:
            for k in range(2):
                draw.rounded_rectangle((x - 46 + k * 48, y - 102, x - 2 + k * 48, y - 42),
                                       radius=6, fill=card_back, outline="white")

        # 名字和筹码
        draw.rounded_rectangle((x - 95, y - 38, x + 95, y + 38), radius=10, fill="#14161a", outline="#555b66")
        draw.text((x, y - 16), seat.name, font=_text_font(20), fill="white", anchor="mm")
        if seat.all_in:
            draw.text((x, y + 15), "全押", font=_text_font(22), fill="#ff5a4d", anchor="mm")
        else:
            draw.text((x, y + 15), _amount(spec, seat.stack_bb), font=_text_font(22), fill="#6cc4ff", anchor="mm")
        if seat.folded:
            draw.rounded_rectangle((x - 40, y - 66, x + 40, y - 40), radius=6, fill="#3a1010", outline="#ff5a4d")
            draw.text((x, y - 53), "弃牌", font=_text_font(18), fill="#ff5a4d", anchor="mm")

        if i == spec.dealer:
            bx, by = dealer_button_position(spec)
            draw.ellipse((bx - 18, by - 18, bx + 18, by + 18), fill="#ffd21f", outline="#8a6d00", width=2)
            draw.text((bx, by), "D", font=_text_font(20), fill="#3a2c00", anchor="mm")

    return image
