"""翻牌模型的输入：把一个翻牌局面变成网络能读的数字。

网络对“一手牌在一个决策点”给出三个动作的频率，输入分两部分：
    牌的部分（HAND_DIM 个数字）    这手牌是什么、在这个翻牌上的牌力、有没有听牌、对对方范围的胜率
    局面的部分（CONTEXT_DIM 个数字）翻牌、底池、筹码、谁有主动权、走到了哪个决策点、双方的范围、对手的统计

这里的数字全部由我们自己的代码算出来，不用求解器给的任何东西。
生成训练数据时求解器会顺带给出每手牌的胜率，但实战时没有求解器，所以训练也不用它，保证训练和实战的输入一致。

牌的编号和 flop_data.py 一致：52 张牌是 点数 × 4 + 花色（点数 2 到 A 是 0 到 12），1326 手牌按 PAIRS 的顺序。
计算用 torch，放在显卡上：算一个局面的胜率要比较 1326 × 1326 手牌 × 1176 种转牌河牌。
"""

from functools import lru_cache
from types import SimpleNamespace

import numpy as np
import torch

from .flop_data import PAIRS, PROFILE_FIELDS, combo_id
from .ranges import _CLASSES
from .river import combos

# 翻牌这条街的 10 个决策点。数字是依次选了第几个动作：没人下注时 0 过牌 1 下注，面对下注时 0 弃牌 1 跟注 2 加注
PATHS = ("", "0", "1", "01", "12", "012", "122", "0122", "1222", "01222")

HAND_STATIC_DIM = 43  # 只和“牌 + 翻牌”有关的部分
HAND_SEAT_DIM = 4  # 还和双方范围有关的部分（同一手牌，在先行动一方手里和在后行动一方手里不一样）
HAND_DIM = HAND_STATIC_DIM + HAND_SEAT_DIM
CONTEXT_DIM = 401

_RUNOUT_CHUNK = 56  # 一次比较多少种转牌河牌；越大越快，占的显存也越多（56 约 1.5 GB）


# ---------- 查表 ----------


def _mask_tables() -> dict[str, np.ndarray]:
    """13 张点数“有没有”的每一种组合（8192 种）-> 最大的点数、最大的几张、能不能组成顺子、一共几张。"""
    high = np.full(8192, -1, dtype=np.int64)
    top = {k: np.zeros(8192, dtype=np.int64) for k in (2, 3, 5)}
    straight = np.full(8192, -1, dtype=np.int64)  # 顺子最大的那张的点数；没有顺子是 -1
    count = np.zeros(8192, dtype=np.int64)
    for mask in range(8192):
        ranks = [r for r in range(12, -1, -1) if mask >> r & 1]
        count[mask] = len(ranks)
        if ranks:
            high[mask] = ranks[0]
        for k in top:
            top[k][mask] = sum(1 << r for r in ranks[:k])
        for best in range(12, 3, -1):
            if all(mask >> r & 1 for r in range(best - 4, best + 1)):
                straight[mask] = best
                break
        else:
            if all(mask >> r & 1 for r in (12, 0, 1, 2, 3)):  # A2345，最大的算 5
                straight[mask] = 3
    return {"high": high, "top2": top[2], "top3": top[3], "top5": top[5], "straight": straight, "count": count}


def _hand_tables() -> dict[str, np.ndarray]:
    pairs = np.array(PAIRS)  # [1326, 2]
    ranks, suits = pairs // 4, pairs % 4
    counts = np.zeros((len(pairs), 13), dtype=np.int64)  # 每个点数有几张
    suited = np.zeros((len(pairs), 4), dtype=np.int64)  # 每个花色里有哪些点数（13 位）
    cards = np.zeros((len(pairs), 52), dtype=np.float32)  # 这手牌是哪两张
    for column in (0, 1):
        np.add.at(counts, (np.arange(len(pairs)), ranks[:, column]), 1)
        np.add.at(suited, (np.arange(len(pairs)), suits[:, column]), 1 << ranks[:, column])
        cards[np.arange(len(pairs)), pairs[:, column]] = 1.0
    class_of = np.zeros(len(pairs), dtype=np.int64)  # 每手牌属于 169 种起手牌里的哪一种
    for index, (name, _) in enumerate(_CLASSES):
        for combo in combos(name):
            class_of[combo_id(combo)] = index
    high, low = ranks.max(1), ranks.min(1)
    encoding = np.zeros((len(pairs), 28), dtype=np.float32)  # 大牌点数 13 + 小牌点数 13 + 同花 + 对子
    encoding[np.arange(len(pairs)), high] = 1.0
    encoding[np.arange(len(pairs)), 13 + low] = 1.0
    encoding[:, 26] = suits[:, 0] == suits[:, 1]
    encoding[:, 27] = high == low
    return {"pairs": pairs, "ranks": ranks, "counts": counts, "suited": suited, "cards": cards,
            "disjoint": (cards @ cards.T == 0).astype(np.float32), "class_of": class_of, "encoding": encoding}


@lru_cache(maxsize=2)
def _on(device: str) -> SimpleNamespace:
    """把查表用的数组放到 device 上，只做一次。"""
    tables = {**_mask_tables(), **_hand_tables()}
    space = SimpleNamespace(**{name: torch.as_tensor(value, device=device) for name, value in tables.items()})
    space.bits = 1 << torch.arange(13, device=device)
    space.class_size = torch.zeros(len(_CLASSES), device=device).index_add_(
        0, space.class_of, torch.ones(len(PAIRS), device=device))
    return space


# ---------- 牌力 ----------


def score(counts: torch.Tensor, suited: torch.Tensor) -> torch.Tensor:
    """一组牌（5 到 7 张）的牌力，整数，越大越强，相等就是平手。

    counts[..., 13] 是每个点数有几张，suited[..., 4] 是每个花色里有哪些点数（13 位的整数）。
    返回值的高位是牌型（0 高牌，1 一对，2 两对，3 三条，4 顺子，5 同花，6 葫芦，7 四条，8 同花顺）。
    """
    t = _on(str(counts.device))

    def present(least: int) -> torch.Tensor:  # 至少有 least 张的点数，写成 13 位
        return ((counts >= least) * t.bits).sum(-1)

    def without(mask: torch.Tensor, *ranks: torch.Tensor) -> torch.Tensor:
        for rank in ranks:
            mask = mask & ~(1 << rank.clamp(min=0))
        return mask

    any1, any2, any3, any4 = present(1), present(2), present(3), present(4)
    in_suit = t.count[suited]
    flush_ranks = suited.gather(-1, in_suit.argmax(-1, keepdim=True)).squeeze(-1)
    is_flush = in_suit.max(-1).values >= 5

    pair, trips, quads = t.high[any2], t.high[any3], t.high[any4]
    second_pair = t.high[without(any2, pair)]
    full_pair = t.high[without(any2, trips)]  # 葫芦里的那一对（可以是另一个三条）
    straight = t.straight[any1]
    straight_flush = torch.where(is_flush, t.straight[flush_ranks], -1)

    kind = torch.zeros_like(any1)
    value = t.top5[any1]
    for level, here, detail in (
        (1, pair >= 0, (pair << 13) | t.top3[without(any1, pair)]),
        (2, second_pair >= 0, pair * 169 + second_pair * 13 + t.high[without(any1, pair, second_pair)]),
        (3, trips >= 0, (trips << 13) | t.top2[without(any1, trips)]),
        (4, straight >= 0, straight),
        (5, is_flush, t.top5[flush_ranks]),
        (6, (trips >= 0) & (full_pair >= 0), trips * 13 + full_pair),
        (7, quads >= 0, quads * 13 + t.high[without(any1, quads)]),
        (8, straight_flush >= 0, straight_flush),
    ):
        kind = torch.where(here, level, kind)
        value = torch.where(here, detail, value)
    return (kind << 26) + value


def _card_sets(cards: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """cards[..., n] 是 n 张牌的编号 -> score 要的两样东西。"""
    t = _on(str(cards.device))
    ranks, suits = cards // 4, cards % 4
    counts = torch.nn.functional.one_hot(ranks, 13).sum(-2)
    suited = (torch.nn.functional.one_hot(suits, 4) * t.bits[ranks][..., None]).sum(-2)
    return counts, suited


def _showdown(scores: torch.Tensor, usable: torch.Tensor, weights: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """按若干种发牌结果比大小。

    scores[R, 1326] 每种结果下每手牌的牌力；usable[R, 1326] 这手牌在这种结果下存不存在（没和公共牌撞）；
    weights[2, 1326] 双方的范围。返回（赢到的, 能遇到的），都是 [2, 1326]：第 s 行是座位 s 的每手牌，
    对的是另一个座位的范围；两者相除就是胜率。和自己共用一张牌的对手牌不算。
    """
    t = _on(str(scores.device))
    live = weights[:, None, :] * usable[None]  # [2, R, 1326]
    wins = (scores[:, :, None] > scores[:, None, :]).float()
    wins += 0.5 * (scores[:, :, None] == scores[:, None, :])
    wins *= t.disjoint  # [R, 我的牌, 对手的牌]
    met = live @ t.disjoint  # met[s] 是“座位 s 的范围”作为对手时，每手牌能遇到的权重
    won_first = torch.einsum("rho,ro->rh", wins, live[1])
    won_second = met[0] - torch.einsum("rho,rh->ro", wins, live[0])
    won = torch.stack([(won_first * usable).sum(0), (won_second * usable).sum(0)])
    possible = torch.stack([(met[1] * usable).sum(0), (met[0] * usable).sum(0)])
    return won, possible


def _ratio(won: torch.Tensor, possible: torch.Tensor) -> torch.Tensor:
    return torch.where(possible > 0, won / possible.clamp(min=1e-9), torch.zeros_like(won))


@torch.no_grad()
def hand_features(board: torch.Tensor, weights: torch.Tensor) -> dict[str, torch.Tensor]:
    """一个局面里每手牌的数字。

    board[3] 是翻牌三张的编号，weights[2, 1326] 是翻牌开始时双方的范围（先行动的一方在前）。
    返回：
        static[1326, HAND_STATIC_DIM]   牌的写法、牌型、听牌、在所有牌里的强弱
        seat[2, 1326, HAND_SEAT_DIM]    现在能赢对方范围多少、算上转牌河牌的胜率、自己范围里的权重、在自己范围里排第几
        class_range[2, 169]             双方范围按 169 种起手牌汇总
        range_equity[2]                 双方整个范围的平均胜率
        exists[1326]                    这手牌有没有和翻牌撞
    """
    device = str(board.device)
    t = _on(device)
    exists = t.cards[:, board].sum(1) == 0
    weights = weights * exists
    board_counts, board_suited = _card_sets(board)
    # 每手牌加上翻牌，共 5 张。花色那一项用“或”而不是加：和翻牌撞了的牌（不存在的牌）加起来会超出查表范围
    counts, suited = t.counts + board_counts, t.suited | board_suited

    # 现在的牌力：对对方的范围，和对所有可能的牌
    now = score(counts, suited)
    strength = _ratio(*_showdown(now[None], exists[None], weights))
    against_all = _ratio(*_showdown(now[None], exists[None], exists.float().expand(2, -1)))[0]

    # 算上转牌和河牌的胜率：把剩下 49 张里任取两张的 1176 种发法都比一遍
    rest = torch.arange(52, device=device)[~torch.isin(torch.arange(52, device=device), board)]
    runouts = torch.combinations(rest, 2)
    won = torch.zeros_like(weights)
    possible = torch.zeros_like(weights)
    for begin in range(0, len(runouts), _RUNOUT_CHUNK):
        extra = runouts[begin : begin + _RUNOUT_CHUNK]
        extra_counts, extra_suited = _card_sets(extra)
        final = score(counts[None] + extra_counts[:, None], suited[None] | extra_suited[:, None])
        usable = exists[None] & (t.cards[:, extra].sum(-1) == 0).T
        part_won, part_possible = _showdown(final, usable, weights)
        won += part_won
        possible += part_possible
    equity = _ratio(won, possible)

    # 在自己范围里排第几：比这手牌胜率低的牌占自己范围的多少
    order = equity.argsort(dim=1)
    sorted_weights = weights.gather(1, order)
    below = (sorted_weights.cumsum(1) - sorted_weights / 2) / weights.sum(1, keepdim=True).clamp(min=1e-9)
    place = torch.zeros_like(equity).scatter_(1, order, below)
    seat = torch.stack([strength, equity, weights / weights.amax(1, keepdim=True).clamp(min=1e-9), place], dim=-1)

    # 听牌
    in_suit = t.count[suited]
    most = in_suit.max(1).values
    own_in_suit = t.suited.gather(1, in_suit.argmax(1, keepdim=True)).squeeze(1)  # 我的两张牌里属于这个花色的点数
    holds = t.count[own_in_suit] >= 1
    flush_draw = (most == 4) & holds
    backdoor = (most == 3) & holds
    flush_high = torch.where((most >= 4) & holds, (t.high[own_in_suit] + 1) / 13.0, 0.0)
    any1 = ((counts >= 1) * t.bits).sum(1)
    completes = (t.straight[any1[:, None] | t.bits[None]] >= 0).sum(1)  # 再来哪几种点数能成顺子
    straight_outs = torch.where(t.straight[any1] >= 0, 0, completes) / 2.0
    overcards = (t.ranks > (board // 4).max()).sum(1) / 2.0

    kind = torch.nn.functional.one_hot(now >> 26, 9).float()
    static = torch.cat([
        t.encoding, kind,
        torch.stack([flush_draw.float(), backdoor.float(), flush_high, straight_outs, overcards, against_all], dim=1),
    ], dim=1) * exists[:, None]

    class_range = torch.zeros(2, len(_CLASSES), device=device).index_add_(1, t.class_of, weights)
    live_size = torch.zeros(len(_CLASSES), device=device).index_add_(0, t.class_of, exists.float())
    total = weights.sum(1).clamp(min=1e-9)
    return {
        "static": static, "seat": seat * exists[None, :, None],
        "class_range": class_range / live_size.clamp(min=1),
        "range_equity": (weights * equity).sum(1) / total,
        "exists": exists,
    }


# ---------- 局面 ----------


def board_features(board: torch.Tensor) -> torch.Tensor:
    """board[S, 3] -> [S, 23]：每个点数几张、几种花色、有没有对子、三张的点数和间隔。花色具体是哪种不重要。"""
    ranks, suits = board // 4, board % 4
    ordered = ranks.sort(dim=1, descending=True).values.float()
    counts = torch.nn.functional.one_hot(ranks, 13).sum(1)
    distinct_suits = torch.nn.functional.one_hot(suits, 4).sum(1).gt(0).sum(1)  # 1 单色，2 两色，3 彩虹
    distinct_ranks = counts.gt(0).sum(1)
    return torch.cat([
        counts / 2.0,
        torch.nn.functional.one_hot(distinct_suits - 1, 3).float(),
        (distinct_ranks == 2).float()[:, None], (distinct_ranks == 1).float()[:, None],
        ordered / 12.0, (ordered[:, :2] - ordered[:, 1:]) / 12.0,
    ], dim=1)


def range_shape(seat: torch.Tensor, bins: int = 10) -> torch.Tensor:
    """一方的范围里，胜率落在各个区间（0-10%、10-20%……）的牌各占多少。

    seat[..., 1326, HAND_SEAT_DIM] 是 hand_features 给的那一项；返回 [..., bins]。
    这是范围的“简写”：不说具体有哪些牌，只说强牌、中等牌、弱牌各有多少。
    """
    equity, weight = seat[..., 1], seat[..., 2]
    place = (equity * bins).long().clamp(max=bins - 1)
    shape = torch.zeros(*seat.shape[:-2], bins, device=seat.device).scatter_add_(-1, place, weight)
    return shape / shape.sum(-1, keepdim=True).clamp(min=1e-9)


def context_features(spot: dict[str, torch.Tensor], node: dict[str, torch.Tensor], compact: bool = False) -> torch.Tensor:
    """每个决策点的“局面的部分”，[N, CONTEXT_DIM]（compact 时少 318 个）。

    spot 里每个局面一行：board[S,3]、pot、stack、rival_seat、initiative（-1 表示没有人）、
        profile[S,10]（按 PROFILE_FIELDS，百分数，没有是 -1）、class_range[S,2,169]、range_equity[S,2]
    node 里每个决策点一行：spot（属于第几个局面）、path（PATHS 里的第几个）、player、pot、put[N,2]、
        available[N,3]、bet_to、allin
    compact=True 时不给双方范围的 169 种起手牌，改给 range_shape[S,2,10]：
        338 个数字几乎能认出“这是哪一个局面”，网络容易把见过的局面背下来；简写逼它学通用的规律。
    """
    s = node["spot"].long()
    actor = node["player"].long()
    rows = torch.arange(len(s), device=s.device)
    pot, stack = spot["pot"][s], spot["stack"][s]
    initiative = spot["initiative"][s].long()
    profile = spot["profile"][s]
    profiled = profile[:, 0] >= 0
    put = node["put"]
    to_call = put.max(1).values - put[rows, actor]
    scalars = torch.stack([
        pot / 100, stack / 100, torch.log1p(stack / pot) / 4,
        actor.float(), (actor == spot["rival_seat"][s]).float(), profiled.float(),
        (initiative == actor).float(), (initiative == 1 - actor).float(), (initiative < 0).float(),
        node["pot"] / 100, to_call / node["pot"], node["allin"].float(),
        node["bet_to"] / 100, node["bet_to"] / node["pot"],
        (profile[:, PROFILE_FIELDS.index("bet_pct")] >= 0).float(),
    ], dim=1)
    ranges = spot["range_shape" if compact else "class_range"][s]
    equity = spot["range_equity"][s]
    return torch.cat([
        board_features(spot["board"].long())[s], scalars,
        torch.nn.functional.one_hot(node["path"].long(), len(PATHS)).float(), node["available"].float(),
        ranges[rows, actor], ranges[rows, 1 - actor],
        equity[rows, actor][:, None], equity[rows, 1 - actor][:, None],
        profile.clamp(min=0) / 100,
    ], dim=1)
