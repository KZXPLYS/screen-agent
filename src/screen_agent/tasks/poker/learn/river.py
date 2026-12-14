"""河牌局面的求解：把双方的范围交给开源求解器，得到每手牌在每个决策点的动作频率。

求解器是 noambrown/poker_solver（MIT 许可）的 Python 参考实现，需要先下载到 tools/poker_solver：
    git clone --depth 1 https://github.com/noambrown/poker_solver.git tools/poker_solver

求解器只解“两人、河牌”这一种局面，而且答案是针对给定的双方范围算的：
范围给得不符合实际，算出来的就是一个不会出现的局面的正确答案。
"""

import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from ....paths import PROJECT_DIR
from .pokerbench import ORDER, preflop_spot
from .strategy import PreflopPolicy

_SOLVER_SRC = PROJECT_DIR / "tools" / "poker_solver" / "python" / "src"
_CHIPS_PER_BB = 100  # 求解器用整数筹码
_RANKS = "AKQJT98765432"
_SUITS = "cdhs"
# 翻牌后的行动顺序：越靠前越没有位置
_POSTFLOP_ORDER = ["SB", "BB", "UTG", "HJ", "CO", "BTN"]


def _solver():
    """导入求解器的模块。没下载时给出明确的提示。"""
    if not _SOLVER_SRC.exists():
        raise FileNotFoundError(
            f"没有找到求解器：{_SOLVER_SRC}\n"
            "请在项目文件夹里运行：git clone --depth 1 https://github.com/noambrown/poker_solver.git tools/poker_solver"
        )
    if str(_SOLVER_SRC) not in sys.path:
        sys.path.insert(0, str(_SOLVER_SRC))
    from algorithms import vector_cfr, vector_eval
    from games import river_holdem

    return river_holdem, vector_cfr, vector_eval


# ---------- 范围 ----------


def combos(hand_class: str) -> list[str]:
    """一种起手牌包含的所有具体组合：AKs -> 4 种，AKo -> 12 种，KK -> 6 种。写法如 "AsKs"。"""
    high, low = hand_class[0], hand_class[1]
    if high == low:
        return [high + a + low + b for i, a in enumerate(_SUITS) for b in _SUITS[i + 1 :]]
    if hand_class.endswith("s"):
        return [high + s + low + s for s in _SUITS]
    return [high + a + low + b for a in _SUITS for b in _SUITS if a != b]


def _classes() -> list[tuple[str, str]]:
    """全部 169 种起手牌，以及每种的一手代表牌（给翻牌前网络用）。"""
    result = []
    for i, high in enumerate(_RANKS):
        result.append((high + high, f"{high}s{high}h"))
        for low in _RANKS[i + 1 :]:
            result.append((high + low + "s", f"{high}s{low}s"))
            result.append((high + low + "o", f"{high}s{low}h"))
    return result


@dataclass(frozen=True)
class PreflopLine:
    """一条两人底池的翻牌前路线：一个人加注，另一个人跟注，其余人弃牌。"""

    opener: str
    caller: str
    open_to_bb: float
    opener_range: tuple[str, ...]  # 具体的牌，如 "AsKs"
    caller_range: tuple[str, ...]
    pot_bb: float
    stack_bb: float  # 双方剩下的筹码

    @property
    def oop(self) -> str:
        """翻牌后先行动（没有位置）的一方。"""
        return min(self.opener, self.caller, key=_POSTFLOP_ORDER.index)


def single_raised_pot(policy: PreflopPolicy, opener: str, caller: str) -> PreflopLine:
    """用翻牌前网络推出“opener 加注、caller 跟注”这条路线上双方的范围。

    加注方的范围是网络在没人入池时会加注的牌；跟注方的范围是网络面对这个加注会跟注的牌
    （会 3bet 的牌不在里面）。
    """
    if ORDER.index(caller) <= ORDER.index(opener):
        raise ValueError("跟注方必须在加注方之后行动")
    _, open_to = policy.evaluate(preflop_spot("", opener, "AsAh"))

    def plays(line: str, position: str, kind: str) -> tuple[str, ...]:
        hands: list[str] = []
        for hand_class, example in _classes():
            probabilities, _ = policy.evaluate(preflop_spot(line, position, example))
            if max(probabilities, key=probabilities.get) == kind:
                hands += combos(hand_class)
        return tuple(hands)

    opener_range = plays("", opener, "raise")
    caller_range = plays(f"{opener}/{open_to}bb", caller, "call")

    # 没参与的盲注留在底池里成为死钱
    dead = sum(blind for position, blind in (("SB", 0.5), ("BB", 1.0)) if position not in (opener, caller))
    return PreflopLine(opener, caller, open_to, opener_range, caller_range,
                       pot_bb=2 * open_to + dead, stack_bb=100 - open_to)


# ---------- 求解 ----------


@dataclass(frozen=True)
class Node:
    """一个决策点：轮到谁、之前这条街发生了什么、有哪些动作、每手牌各动作的频率。"""

    history: str  # "root" 表示这条街还没人行动；否则是用 / 连起来的动作，如 "c/b182"
    player: int  # 0 是没有位置的一方，1 是有位置的一方
    actions: tuple[str, ...]  # c 过牌或跟注，f 弃牌，b182 下注 182 筹码，r400 在跟注之外再加 400
    strategy: tuple[tuple[float, ...], ...]  # strategy[第几手牌][第几个动作]


@dataclass(frozen=True)
class RiverSolution:
    board: tuple[str, ...]
    pot_bb: float
    stack_bb: float
    hands: tuple[tuple[str, ...], tuple[str, ...]]  # 双方的牌，顺序和 strategy 的行一致
    weights: tuple[tuple[float, ...], tuple[float, ...]]
    equity: tuple[tuple[float, ...], tuple[float, ...]]  # 每手牌摊牌时对对方整个范围的胜率
    category: tuple[tuple[int, ...], tuple[int, ...]]  # 每手牌的牌型：0 高牌，1 一对，…，8 同花顺
    nodes: tuple[Node, ...]
    exploitability_pct: float  # 这套打法最多还能被占多少便宜，占底池的百分比；越小越接近最优
    iterations: int
    seconds: float

    def rows(self) -> int:
        """能产出多少条“某手牌在某个决策点”的训练样本。"""
        return sum(len(node.strategy) for node in self.nodes)


Range = Mapping[str, float] | Sequence[str]


def _weights(hand_range: Range) -> dict[str, float]:
    """范围可以是一串牌（每手权重 1），也可以是 牌 -> 权重 的表。"""
    if isinstance(hand_range, Mapping):
        return {hand: float(weight) for hand, weight in hand_range.items() if weight > 0}
    return dict.fromkeys(hand_range, 1.0)


@dataclass
class SolveContext:
    """求解一个局面时用到的内部对象。留着它，之后可以在同一个局面上算“针对某种对手打法的最优应对”。"""

    game: object
    summaries: dict
    blocked: dict
    keep: list[list[int]]  # 每一方真正在范围里的牌，在求解器牌表里的序号
    vector_eval: object


def solve_river(*args, **kwargs) -> RiverSolution:
    """解一个河牌局面，只返回解。参数见 solve_river_with_context。"""
    return solve_river_with_context(*args, **kwargs)[0]


def best_response(context: SolveContext, solution: RiverSolution, hero: int,
                  rival_strategy: dict[str, Sequence[Sequence[float]]]) -> dict[str, list[list[float]]]:
    """对手按 rival_strategy 打的时候，hero 每手牌在每个决策点的最优动作。

    rival_strategy 是 决策点 -> 对手每手牌各动作的频率（行的顺序和 solution.hands 一致）。
    返回 决策点 -> hero 每手牌各动作的频率；最优应对是确定的，所以每行只有一个 1。
    """
    rival = 1 - hero
    total = len(context.game.hands[rival])
    profile = {}
    for node in solution.nodes:
        if node.player != rival:
            continue
        # 求解器的牌表是双方范围的并集；不在对手范围里的牌权重为 0，填什么都不影响结果
        full = [[1.0 / len(node.actions)] * len(node.actions) for _ in range(total)]
        for index, row in zip(context.keep[rival], rival_strategy[node.history]):
            full[index] = list(row)
        profile[node.history] = (list(node.actions), full)
    _, policy = context.vector_eval.best_response(
        context.game, hero, profile, context.summaries[hero], context.blocked[hero]
    )
    return {history: [matrix[i] for i in context.keep[hero]] for history, (_, matrix) in policy.items()}


def solve_river_with_context(
    board: tuple[str, ...],
    pot_bb: float,
    stack_bb: float,
    oop_range: Range,
    ip_range: Range,
    bet_sizes: tuple[float, ...] = (0.33, 0.75),
    raise_sizes: tuple[float, ...] = (0.75,),
    max_raises: int = 2,
    target_pct: float = 0.3,
    max_iterations: int = 400,
) -> tuple[RiverSolution, SolveContext]:
    """解一个河牌局面，返回（解, 求解时的内部对象）。

    范围可以带权重：权重表示这手牌在范围里出现的相对可能性。
    bet_sizes 是允许的下注尺度，raise_sizes 是允许的加注尺度（都是占底池的比例）；
    max_raises 是这条街最多几次下注加加注。
    一直迭代到误差低于 target_pct（占底池的百分比），或者达到 max_iterations。
    """
    if len(board) != 5:
        raise ValueError("河牌局面需要 5 张公共牌")
    river_holdem, vector_cfr, vector_eval = _solver()

    # 求解器要求双方的牌表里出现过的牌力完全相同，否则会报错。
    # 所以给双方同一份牌表（两个范围的并集），不在自己范围里的牌权重设为 0：
    # 权重为 0 的牌不影响对方的计算，输出时再去掉。
    in_range = [_weights(oop_range), _weights(ip_range)]
    live = [h for h in dict.fromkeys([*in_range[0], *in_range[1]]) if h[:2] not in board and h[2:] not in board]
    if not all(any(h in members for h in live) for members in in_range):
        raise ValueError("去掉和公共牌冲突的牌之后，有一方的范围空了")

    game = river_holdem.RiverHoldemGame(
        river_holdem.RiverHoldemConfig(
            board=board,
            pot=round(pot_bb * _CHIPS_PER_BB),
            stacks=(round(stack_bb * _CHIPS_PER_BB),) * 2,
            bet_sizes=bet_sizes,
            oop_first_raises=raise_sizes,
            ip_first_raises=raise_sizes,
            oop_next_raises=raise_sizes,
            ip_next_raises=raise_sizes,
            include_all_in=False,
            max_raises=max_raises,
            ranges=(live, live),
            range_weights=tuple([members.get(h, 0.0) for h in live] for members in in_range),
        )
    )

    summaries = {0: vector_eval.build_strength_summary(game.hands[1]),
                 1: vector_eval.build_strength_summary(game.hands[0])}
    blocked = {player: vector_eval.build_blocked_indices(game.hands[player], summaries[player]) for player in (0, 1)}
    trainer = vector_cfr.VectorCFRTrainer(
        game, vector_cfr.VectorCFRConfig(use_plus=True, linear_weighting=True, alternating=True)
    )

    start = time.perf_counter()
    done = 0
    while True:
        step = min(50, max_iterations - done)
        trainer.run(step)
        done += step
        profile = trainer.average_strategy_profile()
        gap_pct = vector_eval.exploitability(game, profile, summaries, blocked) / game.base_pot * 100
        if gap_pct <= target_pct or done >= max_iterations:
            break

    def name(hand) -> str:
        return river_holdem.card_str(hand.cards[0]) + river_holdem.card_str(hand.cards[1])

    def showdown_equity(player: int) -> tuple[float, ...]:
        """每手牌对对方范围的摊牌胜率（平分算一半），已经排除了和自己的牌冲突的对手牌。"""
        rival = game.hand_weights[1 - player]
        # 底池设为 1、已投入设为 0，求解器算出的“摊牌价值”就是 赢的权重 + 平分权重的一半
        won = vector_eval.showdown_values(game.hands[player], summaries[player], blocked[player], rival, 1.0, 0.0)
        possible = vector_eval.valid_opp_weights(blocked[player], rival)
        return tuple(w / p if p > 0 else 0.0 for w, p in zip(won, possible))

    # 只保留每一方真正在范围里的牌（权重大于 0 的）
    keep = [[i for i, w in enumerate(game.hand_weights[p]) if w > 0] for p in (0, 1)]

    def kept(player: int, values) -> tuple:
        return tuple(values[i] for i in keep[player])

    nodes = tuple(
        Node(history, player, tuple(actions), kept(player, [tuple(row) for row in matrix]))
        for player in (0, 1)
        for history, (actions, matrix) in profile[player].items()
    )
    solution = RiverSolution(
        board=tuple(board),
        pot_bb=pot_bb,
        stack_bb=stack_bb,
        hands=tuple(kept(p, [name(h) for h in game.hands[p]]) for p in (0, 1)),
        weights=tuple(kept(p, game.hand_weights[p]) for p in (0, 1)),
        equity=tuple(kept(p, showdown_equity(p)) for p in (0, 1)),
        category=tuple(kept(p, [h.strength[0] for h in game.hands[p]]) for p in (0, 1)),
        nodes=nodes,
        exploitability_pct=gap_pct,
        iterations=done,
        seconds=time.perf_counter() - start,
    )
    return solution, SolveContext(game, summaries, blocked, keep, vector_eval)
