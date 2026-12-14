"""批量生成河牌训练数据：随机造局面、求解、把结果整理成“输入 + 各动作频率”。

为了让模型学到的打法不依赖某一种固定的范围，每个局面都会随机改变：
    公共牌        随机 5 张
    翻牌前路线    从几条两人底池的路线里选一条，决定双方的基础范围和谁是进攻方
    范围形状      完整、去掉最强的一部分（封顶）、去掉最弱的一部分（偏强）、去掉中间（两极）
    底池大小      原始底池，或者放大若干倍（相当于翻牌和转牌有过下注）

范围形状和底池放大是对“翻牌和转牌怎么打过来的”的粗略模拟，不是求解出来的。

为了让模型学会按对手调整，每个局面里还会让对手偏离均衡打法（跟注太多或太少、下注太多或太少），
然后算出针对这种对手的最优应对。答案是“均衡打法”和“最优应对”的混合：对手偏离得越多，越偏向最优应对。
对手的偏离程度用两个数告诉模型：他面对下注时的弃牌率、他的下注加注频率，各自比均衡高还是低。
"""

import math
import random
from dataclasses import dataclass

import numpy as np

from .river import PreflopLine, RiverSolution, SolveContext, _solver, best_response, solve_river_with_context

# 模型的输出：各动作的频率。下注分两档，加注只有一档
ACTIONS = ["fold", "check", "call", "bet_small", "bet_big", "raise"]

RIVER_FEATURES = (
    ["摊牌胜率", "在自己范围里的强度排名"]
    + [f"牌型={name}" for name in ("高牌", "一对", "两对", "三条", "顺子", "同花", "葫芦", "四条", "同花顺")]
    + ["挡住对手最强牌的比例"]
    + ["我方范围平均胜率", "我方强牌占比", "我方弱牌占比", "对方强牌占比", "对方弱牌占比"]
    + ["我有位置", "我是翻牌前进攻方", "底池大小", "后手与底池之比", "跟注赔率", "面对的下注占底池比例"]
    + ["本街加注次数=0", "本街加注次数=1", "本街加注次数=2"]
    + ["我本街先过牌了", "我本街下过注", "对方过牌到我"]
    + ["公共牌有对子", "公共牌有两对或三条", "三张同花色", "四张同花色", "顺子可能性", "最大点数"]
    + ["有对手统计", "对手弃牌偏差", "对手攻击偏差"]
)

_RANKS = "23456789TJQKA"
_SHAPES = ["完整", "封顶", "偏强", "两极"]
_SHAPE_WEIGHTS = [0.4, 0.2, 0.3, 0.1]
_REMOVED = 0.15  # 被“去掉”的牌保留的权重：范围很少被切得一干二净


@dataclass(frozen=True)
class RiverSpot:
    board: tuple[str, ...]
    pot_bb: float
    stack_bb: float
    oop: dict[str, float]  # 没有位置一方的范围：牌 -> 权重
    ip: dict[str, float]
    oop_is_aggressor: bool  # 没有位置的一方是不是翻牌前的进攻方
    description: str


# ---------- 造局面 ----------


def _shape(hands: tuple[str, ...], board: tuple[str, ...], rng: random.Random) -> tuple[dict[str, float], str]:
    """给一个基础范围随机套上一种形状，返回 牌 -> 权重。"""
    river_holdem, _, _ = _solver()
    board_ids = river_holdem.parse_cards(board)
    live = [h for h in hands if h[:2] not in board and h[2:] not in board]
    strength = {h: river_holdem.evaluate_7(river_holdem.parse_cards([h[:2], h[2:]]) + board_ids) for h in live}
    ordered = sorted(live, key=strength.get)  # 从弱到强
    shape = rng.choices(_SHAPES, _SHAPE_WEIGHTS)[0]

    if shape == "封顶":
        low, high = 1 - rng.uniform(0.1, 0.4), 1.0  # 最强的一段被去掉
    elif shape == "偏强":
        low, high = 0.0, rng.uniform(0.2, 0.6)  # 最弱的一段被去掉
    elif shape == "两极":
        low, high = rng.uniform(0.2, 0.4), rng.uniform(0.6, 0.8)  # 中间一段被去掉
    else:
        low, high = 2.0, 2.0  # 什么都不去掉

    count = len(ordered)
    return {h: _REMOVED if low <= i / count < high else 1.0 for i, h in enumerate(ordered)}, shape


def random_spot(rng: random.Random, lines: list[PreflopLine]) -> RiverSpot:
    line = rng.choice(lines)
    deck = [rank + suit for rank in _RANKS for suit in "cdhs"]
    board = tuple(rng.sample(deck, 5))

    opener, opener_shape = _shape(line.opener_range, board, rng)
    caller, caller_shape = _shape(line.caller_range, board, rng)

    # 底池放大：相当于翻牌和转牌双方各投入了同样多的筹码
    growth = rng.choices([1.0, rng.uniform(1.5, 3), rng.uniform(3, 8)], [0.4, 0.3, 0.3])[0]
    growth = min(growth, 1 + 2 * (line.stack_bb - 5) / line.pot_bb)  # 至少留 5 个大盲的后手
    pot = line.pot_bb * growth
    stack = line.stack_bb - (pot - line.pot_bb) / 2

    opener_is_oop = line.oop == line.opener
    oop, ip = (opener, caller) if opener_is_oop else (caller, opener)
    return RiverSpot(
        board=board,
        pot_bb=round(pot, 2),
        stack_bb=round(stack, 2),
        oop=oop,
        ip=ip,
        oop_is_aggressor=opener_is_oop,
        description=f"{line.opener} 加注 {line.caller} 跟注，加注方范围{opener_shape}，跟注方范围{caller_shape}，底池放大 {growth:.1f} 倍",
    )


# ---------- 把求解结果整理成训练样本 ----------


def _board_features(board: tuple[str, ...]) -> list[float]:
    ranks = [_RANKS.index(card[0]) for card in board]
    suits = [card[1] for card in board]
    rank_counts = sorted((ranks.count(r) for r in set(ranks)), reverse=True)
    most_suited = max(suits.count(s) for s in set(suits))
    # 顺子可能性：任意连续 5 个点数的窗口里，公共牌最多占了几个不同的点数（A 可以当 1）
    present = set(ranks) | ({-1} if 12 in ranks else set())
    connected = max(sum(r in present for r in range(low, low + 5)) for low in range(-1, 9))
    return [
        float(rank_counts[0] >= 2),
        float(rank_counts[0] >= 3 or rank_counts[:2] == [2, 2]),
        float(most_suited >= 3),
        float(most_suited >= 4),
        connected / 5,
        max(ranks) / 12,
    ]


def _rank_in_range(equity: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """每手牌在自己范围里的强度排名：比它弱的牌占多少权重（同样强的算一半）。"""
    order = np.argsort(equity, kind="stable")
    sorted_equity, sorted_weights = equity[order], weights[order]
    below = np.concatenate([[0.0], np.cumsum(sorted_weights)])
    left = np.searchsorted(sorted_equity, sorted_equity, side="left")
    right = np.searchsorted(sorted_equity, sorted_equity, side="right")
    rank = np.empty_like(equity)
    rank[order] = (below[left] + below[right]) / 2 / below[-1]
    return rank


def _blocks_top(hands: tuple[str, ...], rival_hands: tuple[str, ...], rival_equity: np.ndarray,
                rival_weights: np.ndarray) -> np.ndarray:
    """每手牌挡住了对手最强那十分之一范围里多大的比例（我拿着的牌，对手就不可能有）。"""
    order = np.argsort(-rival_equity, kind="stable")
    cumulative = np.cumsum(rival_weights[order])
    top = order[: int(np.searchsorted(cumulative, 0.1 * cumulative[-1])) + 1]
    total = float(rival_weights[top].sum())
    by_card: dict[str, float] = {}
    by_hand: dict[frozenset, float] = {}
    for i in top:
        hand = rival_hands[i]
        for card in (hand[:2], hand[2:]):
            by_card[card] = by_card.get(card, 0.0) + rival_weights[i]
        by_hand[frozenset((hand[:2], hand[2:]))] = rival_weights[i]
    return np.array([
        (by_card.get(h[:2], 0.0) + by_card.get(h[2:], 0.0) - by_hand.get(frozenset((h[:2], h[2:])), 0.0)) / total
        for h in hands
    ])


def _situation(history: str, player: int, pot: float, stack: float):
    """重放这条街已经发生的动作，得到轮到 player 时的情况。金额单位是求解器的筹码。"""
    tokens = [] if history == "root" else history.split("/")
    contrib, raises, actor = [0.0, 0.0], 0, 0
    for token in tokens:
        if token[0] in "br":
            to_call = max(contrib) - contrib[actor]
            contrib[actor] += int(token[1:]) + (to_call if token[0] == "r" else 0)
            raises += 1
        actor = 1 - actor  # 这里出现的 c 都是过牌：跟注会直接结束这条街
    if actor != player:
        raise ValueError(f"决策点 {history!r} 轮到的人和记录不一致")
    to_call = max(contrib) - contrib[player]
    pot_now = pot + sum(contrib)
    own = tokens[player::2]  # 我自己在这条街做过的动作
    return {
        "tokens": tokens,
        "to_call": to_call,
        "pot_now": pot_now,
        "remaining": stack - contrib[player],
        "raises": raises,
        "i_checked": bool(own) and own[0] == "c",
        "i_bet": any(t[0] in "br" for t in own),
        "rival_checked": bool(tokens) and tokens[-1] == "c",
    }


def _action_names(actions: tuple[str, ...], to_call: float, pot_now: float) -> list[str]:
    """把求解器的动作记号翻译成模型的输出名。"""
    bets = sorted((int(a[1:]), i) for i, a in enumerate(actions) if a[0] == "b")
    names = []
    for i, action in enumerate(actions):
        if action == "c":
            names.append("call" if to_call > 0 else "check")
        elif action == "f":
            names.append("fold")
        elif action[0] == "r":
            names.append("raise")
        elif len(bets) >= 2:
            names.append("bet_small" if i == bets[0][1] else "bet_big")
        else:  # 筹码不够时两档下注会合并成一档，按它占底池的比例归类
            names.append("bet_small" if bets[0][0] / pot_now <= 0.5 else "bet_big")
    return names


def _targets(actions: tuple[str, ...], strategy: np.ndarray, to_call: float, pot_now: float):
    """把求解器的动作映射到模型的 6 个输出上，返回（各动作频率, 哪些动作合规）。"""
    target = np.zeros((len(strategy), len(ACTIONS)), dtype=np.float32)
    mask = np.zeros(len(ACTIONS), dtype=bool)
    for i, name in enumerate(_action_names(actions, to_call, pot_now)):
        column = ACTIONS.index(name)
        target[:, column] += strategy[:, i]
        mask[column] = True
    return target, mask


def hand_and_range_features(hands, equity, weights, category, rival_hands, rival_equity, rival_weights):
    """一方范围里每手牌的牌力特征（每手牌一行），以及双方范围的整体特征。

    训练和实战都调用这个函数，保证模型在两边看到的数字算法完全相同。
    equity、weights 是这一方每手牌的摊牌胜率和权重；rival_* 是对方的。
    """
    equity, weights = np.asarray(equity, dtype=float), np.asarray(weights, dtype=float)
    rival_equity, rival_weights = np.asarray(rival_equity, dtype=float), np.asarray(rival_weights, dtype=float)

    one_hot = np.zeros((len(equity), 9))
    one_hot[np.arange(len(equity)), category] = 1.0
    per_hand = np.column_stack([
        equity,
        _rank_in_range(equity, weights),
        one_hot,
        _blocks_top(hands, rival_hands, rival_equity, rival_weights),
    ])

    def share(values: np.ndarray, w: np.ndarray, mask: np.ndarray) -> float:
        return float(w[mask].sum() / w.sum())

    whole_range = [
        float((equity * weights).sum() / weights.sum()),
        share(equity, weights, equity >= 0.8), share(equity, weights, equity <= 0.2),
        share(rival_equity, rival_weights, rival_equity >= 0.8), share(rival_equity, rival_weights, rival_equity <= 0.2),
    ]
    return per_hand, whole_range


def situation_features(is_ip: bool, is_aggressor: bool, pot_now: float, remaining: float, to_call: float,
                       raises: int, i_checked: bool, i_bet: bool, rival_checked: bool) -> list[float]:
    """轮到我时的局面特征。金额以大盲为单位；pot_now 包含这条街已经下的注。"""
    before_bet = pot_now - to_call
    return [
        float(is_ip),
        float(is_aggressor),
        math.log1p(pot_now) / math.log1p(300),
        min(math.log1p(remaining / pot_now) / math.log1p(20), 1.0),
        to_call / (pot_now + to_call),
        min(to_call / before_bet, 3.0) / 3,
        float(raises == 0), float(raises == 1), float(raises >= 2),
        float(i_checked), float(i_bet), float(rival_checked),
    ]


# ---------- 对手偏离均衡 ----------

_SMOOTH = 0.03  # 改动前先把频率抹平一点：均衡里“从不这样做”的牌，偏离均衡的对手也可能这样做
_SHIFT = 2.0  # 偏离的力度
UNKNOWN_TENDENCY = [0.0, 0.0, 0.0]  # 不了解对手时，三项对手输入都是 0，模型按均衡打


@dataclass(frozen=True)
class Profile:
    """对手偏离均衡的方式。两个数都在 -1 到 1 之间，0 表示按均衡打。"""

    call_bias: float  # 正：面对下注时跟得太多（跟注站）；负：弃得太多
    aggr_bias: float  # 正：下注和加注太多（爱诈唬）；负：太被动

    @property
    def strength(self) -> float:
        """偏离得有多厉害，0 到 1。答案里“最优应对”占的比重就是它。"""
        return min(1.0, max(abs(self.call_bias), abs(self.aggr_bias)))


NEUTRAL = Profile(0.0, 0.0)


def random_profile(rng: np.random.Generator) -> Profile:
    """随机抽一种对手。约三分之一是不了解的对手（按均衡处理）。"""
    if rng.random() < 0.35:
        return NEUTRAL
    call = float(rng.uniform(-1, 1)) if rng.random() < 0.8 else 0.0
    aggr = float(rng.uniform(-1, 1)) if rng.random() < 0.8 else 0.0
    return Profile(call, aggr)


def perturb(actions: tuple[str, ...], strategy: np.ndarray, profile: Profile) -> np.ndarray:
    """把一个决策点上的均衡打法，改成按 profile 偏离后的打法。"""
    if profile == NEUTRAL:
        return strategy
    facing = "f" in actions  # 有“弃牌”这个选项，说明正面对着下注
    factor = np.ones(len(actions))
    for i, action in enumerate(actions):
        if action[0] in "br":
            factor[i] = math.exp(_SHIFT * profile.aggr_bias)
        elif action == "f":
            factor[i] = math.exp(-_SHIFT * profile.call_bias)
        elif facing:  # 跟注
            factor[i] = math.exp(_SHIFT * profile.call_bias)
        else:  # 过牌
            factor[i] = math.exp(-_SHIFT * profile.aggr_bias)
    shifted = (strategy + _SMOOTH) * factor
    return shifted / shifted.sum(axis=1, keepdims=True)


def _deviation(value: float, reference: float) -> float:
    """value 比 reference 高还是低、差多少，压到 -1 到 1 之间。"""

    def logit(p: float) -> float:
        p = min(max(p, 0.01), 0.99)
        return math.log(p / (1 - p))

    return max(-1.0, min(1.0, (logit(value) - logit(reference)) / 4))


def tendency_features(fold: float, fold_reference: float, aggression: float, aggression_reference: float,
                      fold_confidence: float = 1.0, aggression_confidence: float = 1.0) -> list[float]:
    """对手的三项输入：有没有统计、弃牌率偏差、攻击频率偏差。

    reference 是均衡打法下的数值。confidence 在 0 到 1 之间：统计样本少时把偏差往 0 拉，少做调整。
    训练和实战都调用这个函数。
    """
    return [
        1.0,
        _deviation(fold, fold_reference) * fold_confidence,
        _deviation(aggression, aggression_reference) * aggression_confidence,
    ]


def _tokens(history: str) -> list[str]:
    return [] if history == "root" else history.split("/")


def _own_reach(tokens: list[str], player: int, strategies: dict, hands: int) -> np.ndarray:
    """每手牌按自己的打法走到这个决策点的可能性：把自己之前每一步选这个动作的频率乘起来。"""
    reach = np.ones(hands)
    for depth in range(player, len(tokens), 2):
        actions, matrix = strategies["/".join(tokens[:depth]) or "root"]
        reach = reach * matrix[:, actions.index(tokens[depth])]
    return reach


def tendencies(player: int, own: dict, other: dict, own_weights: np.ndarray, other_weights: np.ndarray):
    """一个玩家在这个局面里表现出来的两项倾向：（面对下注时的弃牌率, 下注加注的频率）。

    own 是他的打法，other 是对方的打法（用来算每个决策点出现的可能性）。
    这两个数对应 HUD 上的“河牌面对下注弃牌”和“河牌攻击频率”。
    """
    fold_made = fold_chances = aggressive_made = chances = 0.0
    for history, (actions, matrix) in own.items():
        tokens = _tokens(history)
        reach = own_weights * _own_reach(tokens, player, own, len(own_weights))
        other_reach = other_weights * _own_reach(tokens, 1 - player, other, len(other_weights))
        mass = reach * float(other_reach.sum() / other_weights.sum())
        aggressive = matrix[:, [i for i, a in enumerate(actions) if a[0] in "br"]].sum(axis=1)
        aggressive_made += float((mass * aggressive).sum())
        chances += float(mass.sum())
        if "f" in actions:
            fold_made += float((mass * matrix[:, actions.index("f")]).sum())
            fold_chances += float(mass.sum())
    return (fold_made / fold_chances if fold_chances > 0 else 0.5), aggressive_made / chances


def rows_from_solution(solution: RiverSolution, context: SolveContext, oop_is_aggressor: bool,
                       rng: np.random.Generator, max_rows: int, profiles: tuple[Profile, Profile] | None = None):
    """从一个局面的解里抽取训练样本，返回（输入, 各动作频率, 合规动作, 双方在均衡下的两项倾向）。

    profiles[p] 是玩家 p 当对手时偏离均衡的方式；不给就随机抽。
    抽样的概率和“这个决策点、这手牌实际出现的可能性”成正比：
    几乎不会出现的情况，算出来的打法没有意义，不应该拿来训练。
    """
    if profiles is None:
        profiles = (random_profile(rng), random_profile(rng))
    chips = 100.0
    pot, stack = solution.pot_bb * chips, solution.stack_bb * chips
    board = _board_features(solution.board)
    weights = [np.array(solution.weights[p]) for p in (0, 1)]
    equilibrium = [
        {node.history: (node.actions, np.array(node.strategy)) for node in solution.nodes if node.player == p}
        for p in (0, 1)
    ]

    hand_features, range_features = [], []
    for p in (0, 1):
        per_hand, whole_range = hand_and_range_features(
            solution.hands[p], solution.equity[p], solution.weights[p], solution.category[p],
            solution.hands[1 - p], solution.equity[1 - p], solution.weights[1 - p],
        )
        hand_features.append(per_hand)
        range_features.append(whole_range)

    inputs, targets, masks, reaches, references = [], [], [], [], []
    for hero in (0, 1):
        rival = 1 - hero
        profile = profiles[rival]
        rival_play = {h: (a, perturb(a, m, profile)) for h, (a, m) in equilibrium[rival].items()}
        fold_reference, aggression_reference = tendencies(
            rival, equilibrium[rival], equilibrium[hero], weights[rival], weights[hero])
        references.append((fold_reference, aggression_reference))

        if profile == NEUTRAL:
            tendency, answers = UNKNOWN_TENDENCY, equilibrium[hero]
        else:
            fold, aggression = tendencies(rival, rival_play, equilibrium[hero], weights[rival], weights[hero])
            tendency = tendency_features(fold, fold_reference, aggression, aggression_reference)
            response = best_response(context, solution, hero, {h: m for h, (_, m) in rival_play.items()})
            mix = profile.strength
            answers = {h: (a, (1 - mix) * m + mix * np.array(response[h])) for h, (a, m) in equilibrium[hero].items()}

        for history, (actions, answer) in answers.items():
            s = _situation(history, hero, pot, stack)
            reach = _own_reach(s["tokens"], hero, answers, len(weights[hero]))
            rival_reach = weights[rival] * _own_reach(s["tokens"], rival, rival_play, len(weights[rival]))
            appears = float(rival_reach.sum() / weights[rival].sum())  # 对手把牌局带到这个决策点的可能性

            target, mask = _targets(actions, answer, s["to_call"], s["pot_now"])
            situation = situation_features(
                is_ip=hero == 1, is_aggressor=oop_is_aggressor == (hero == 0),
                pot_now=s["pot_now"] / chips, remaining=s["remaining"] / chips, to_call=s["to_call"] / chips,
                raises=s["raises"], i_checked=s["i_checked"], i_bet=s["i_bet"], rival_checked=s["rival_checked"],
            )
            shared = np.array(range_features[hero] + situation + board + tendency)
            inputs.append(np.column_stack([hand_features[hero], np.tile(shared, (len(answer), 1))]))
            targets.append(target)
            masks.append(np.tile(mask, (len(answer), 1)))
            reaches.append(reach * weights[hero] / weights[hero].max() * appears)

    x, y, m, reach = (np.concatenate(parts) for parts in (inputs, targets, masks, reaches))
    assert x.shape[1] == len(RIVER_FEATURES)
    usable = np.flatnonzero(reach > 1e-4)
    chosen = rng.choice(usable, size=min(max_rows, len(usable)), replace=False, p=reach[usable] / reach[usable].sum())
    return x[chosen].astype(np.float32), y[chosen].astype(np.float32), m[chosen], references


def generate(task: tuple[int, int, list[PreflopLine], int]):
    """生成一个局面的样本。给多进程用，所以参数打包成一个元组。"""
    index, seed, lines, max_rows = task
    spot = random_spot(random.Random(seed * 1_000_003 + index), lines)
    try:
        solution, context = solve_river_with_context(spot.board, spot.pot_bb, spot.stack_bb, spot.oop, spot.ip)
    except ValueError as error:  # 例如某一方的范围和公共牌冲突后空了
        return index, None, f"{spot.description}：{error}"
    x, y, m, references = rows_from_solution(
        solution, context, spot.oop_is_aggressor, np.random.default_rng(seed * 7919 + index), max_rows)
    info = {
        "seconds": solution.seconds, "iterations": solution.iterations,
        "exploitability_pct": solution.exploitability_pct, "all_rows": solution.rows(),
        "description": spot.description, "board": " ".join(spot.board), "pot_bb": spot.pot_bb, "stack_bb": spot.stack_bb,
        "references": references,
    }
    return index, (x, y, m), info
