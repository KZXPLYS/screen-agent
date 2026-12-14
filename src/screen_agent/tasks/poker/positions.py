"""位置名称：根据人数和庄家位，算出每个座位叫什么。"""


def position_names(players: int) -> list[str]:
    """players 人桌的位置名，从庄家开始按顺时针（也就是行动顺序）排列。

    6 人桌：BTN SB BB UTG HJ CO
    9 人桌：BTN SB BB UTG UTG+1 UTG+2 LJ HJ CO
    """
    if not 2 <= players <= 10:
        raise ValueError(f"人数必须在 2 到 10 之间：{players}")
    if players == 2:
        return ["BTN", "BB"]  # 单挑时庄家同时是小盲

    others = players - 3  # 除了庄家和大小盲之外的人数
    if others <= 2:
        rest = ["LJ", "HJ", "CO"][3 - others :]
    elif others == 3:
        rest = ["UTG", "HJ", "CO"]
    else:
        rest = ["UTG"] + [f"UTG+{i}" for i in range(1, others - 3)] + ["LJ", "HJ", "CO"]
    return ["BTN", "SB", "BB"] + rest


def position_of(seat: int, dealer: int, players: int) -> str:
    """seat 号座位的位置名。座位按顺时针编号，dealer 是庄家的座位号。"""
    return position_names(players)[(seat - dealer) % players]
