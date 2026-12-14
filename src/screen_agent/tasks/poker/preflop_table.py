"""翻牌前的打法表：让 GTOpen 提前把翻牌前解好，存成文件，打牌时只查表。

求解一次要十几秒到几分钟，但翻牌前的解只取决于“谁坐哪个位置、每个人的统计”，和我拿什么牌无关。
所以可以坐下时先解好，把每个决策点上 169 种起手牌的打法存下来，之后每次决策只是查表。

一共两种表：
    均衡表    不看对手，整张桌子一起解。一张表里有全部 6 个位置的打法。
    针对表    我坐某个位置，其余 5 个座位按各自的统计套上对手模型，只解我这个座位。每个位置一张。

每个人的筹码不一样时，我换一个位置，每个位置上的筹码也跟着换，是另一张牌桌，
所以均衡表也要每个位置各解一张（equilibrium-位置.npz），里面只存我那个位置的打法。

对手模型只用 HUD 上看得到的三个数：VPIP、PFR、3bet。GTOpen 还必须要一个“面对 3bet 的弃牌率”，
HUD 上没有，所以对所有人填同一个常见值（FOLD_TO_3BET），它不算对手信息。

表里只存“实际可能走到”的决策点：从第一个行动的人开始，一路上每个动作的出现概率乘起来，
低于 MIN_PROBABILITY 的路线不再往下存。查不到的局面由策略退回翻牌前网络。
"""

import json
import time
from collections import deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .gtopen import GTOpen
from .spot import Action, PlayerStats

POSITIONS = ["UTG", "HJ", "CO", "BTN", "SB", "BB"]  # 翻牌前的行动顺序，也是顺时针的座位顺序
STACK = 100.0
FOLD_TO_3BET = 55.0  # 百分数。HUD 上没有这一项，对所有对手用同一个常见值
MIN_PROBABILITY = 1e-4  # 出现概率低于这个数的路线不存
# 均衡表存得更全：对手实际的打法和均衡差得远（例如跟注站常常跟注别人的 3bet），
# 这些路线在均衡里很少见，针对表里又没有，要靠均衡表兜底
EQUILIBRIUM_MIN_PROBABILITY = 1e-6
OWN_FLOOR = 0.05  # 解的是谁的座位，他自己的动作至少按这个概率算：这样他很少做的动作后面的局面也会存下来
MIN_HANDS = 100  # 对手的统计少于这么多手时不建模型

_RANKS = "23456789TJQKA"


def _class_name(index: int) -> str:
    row, column = divmod(index, 13)
    if row == column:
        return _RANKS[row] * 2
    high, low = max(row, column), min(row, column)
    return _RANKS[high] + _RANKS[low] + ("s" if row > column else "o")


# GTOpen 给 169 种起手牌排的顺序：第 i 个是 CLASS_NAMES[i]，写法如 "AA"、"AKs"、"72o"
CLASS_NAMES = [_class_name(i) for i in range(169)]
_CLASS_INDEX = {name: i for i, name in enumerate(CLASS_NAMES)}


def hand_class(cards: tuple[str, str]) -> int:
    """我的两张牌（如 ("Ah", "Kd")）是 169 种起手牌里的第几种。"""
    first, second = sorted(cards, key=lambda card: _RANKS.index(card[0]), reverse=True)
    if first[0] == second[0]:
        return _CLASS_INDEX[first[0] * 2]
    return _CLASS_INDEX[first[0] + second[0] + ("s" if first[1] == second[1] else "o")]


def tree_config(stacks: list[float] | None = None) -> dict:
    """交给 GTOpen 的牌桌设置：6 人桌，下注尺度和模拟器里的对手一致。

    stacks 是每个位置的筹码（按 POSITIONS 的顺序）；不给就是每人 100 个大盲。
    """
    config = _tree_config()
    if stacks is not None and any(stack != STACK for stack in stacks):
        config["stack"] = max(stacks)
        config["stacks"] = list(stacks)
    return config


def _tree_config() -> dict:
    return {
        "positions": POSITIONS, "stack": STACK, "posts": [0, 0, 0, 0, 0.5, 1.0],
        "limp": True,  # 允许平跟：跟注站大部分牌都是平跟进来的
        "open_raises": [2.5], "limper_extra": 1.0,  # 第一次加注到 2.5，前面每有一个平跟的人多加 1
        "raise_mults": [3.0], "fourbet_mults": [2.3],  # 3bet 是对方的 3 倍，4bet 是 2.3 倍
        # 加到超过筹码的 35% 就算全押（筹码按加注的人和还在的对手里较少的算），100 个大盲时第 4 次加注就是全押
        "max_raises": 4, "allin_threshold": 0.35,
        "add_allin": False,
        "realization": "leafnet", "leaf_net": "v4",  # 进了翻牌以后每手牌值多少，用 GTOpen 自带的估值网络
    }


def hud_stats(stats: PlayerStats | None) -> dict | None:
    """把一个对手的统计变成 GTOpen 建模型要的数字；统计太少时返回 None。"""
    if stats is None or stats.hands < MIN_HANDS or None in (stats.vpip, stats.pfr, stats.three_bet):
        return None
    pfr = min(stats.pfr, stats.vpip)
    return {"vpip": round(100 * stats.vpip, 1), "pfr": round(100 * pfr, 1),
            "threebet": round(100 * stats.three_bet, 1), "fold_to_3bet": FOLD_TO_3BET}


def bucket(stack: float, hero_stack: float, buckets: list[float]) -> float:
    """把一个对手的筹码归到最近的一档。

    比我多的部分用不上（两个人对打时只有较少的那份筹码起作用），所以先按我的筹码封顶。
    """
    capped = min(stack, hero_stack)
    return min(buckets, key=lambda level: abs(level - capped))


def seating(hero_position: str, players: list[str]) -> dict[str, str]:
    """我坐 hero_position 时，每个位置上是谁。players 是从我的下家开始顺时针的对手名字。"""
    start = POSITIONS.index(hero_position)
    return {POSITIONS[(start + 1 + k) % len(POSITIONS)]: name for k, name in enumerate(players)}


# ---------- 一张表 ----------


@dataclass
class Node:
    """一个决策点。"""

    actor: int  # 轮到第几个座位（POSITIONS 里的序号）
    level: float  # 目前要跟到多少（所有人里投入最多的那个数）
    actions: list[tuple[str, float]]  # 可选的动作：(种类, 加到多少)；种类是 fold、check、call、raise、jam
    strategy: np.ndarray | None  # [动作, 169 种起手牌] 的频率；没存这个座位的打法时为 None


class Table:
    """一张打法表：路线（每一步选了第几个动作）-> 决策点。"""

    def __init__(self, nodes: dict[tuple[int, ...], Node], meta: dict) -> None:
        self.nodes = nodes
        self.meta = meta

    def save(self, path: Path) -> None:
        paths = list(self.nodes)
        with_strategy = [p for p in paths if self.nodes[p].strategy is not None]
        most = max(len(self.nodes[p].actions) for p in paths)
        strategies = np.zeros((len(with_strategy), most, 169), dtype=np.float16)
        for row, p in enumerate(with_strategy):
            strategy = self.nodes[p].strategy
            strategies[row, : len(strategy)] = strategy
        row_of = {p: row for row, p in enumerate(with_strategy)}
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            paths=np.array([".".join(map(str, p)) for p in paths]),
            actor=np.array([self.nodes[p].actor for p in paths], dtype=np.int8),
            level=np.array([self.nodes[p].level for p in paths], dtype=np.float32),
            actions=np.array([json.dumps(self.nodes[p].actions) for p in paths]),
            row=np.array([row_of.get(p, -1) for p in paths], dtype=np.int32),
            strategies=strategies,
            meta=np.array(json.dumps(self.meta, ensure_ascii=False)),
        )

    @classmethod
    def load(cls, path: Path) -> "Table":
        with np.load(path, allow_pickle=False) as saved:
            strategies = saved["strategies"].astype(np.float32)
            nodes = {}
            for text, actor, level, actions, row in zip(saved["paths"], saved["actor"], saved["level"],
                                                        saved["actions"], saved["row"]):
                choices = [(kind, to) for kind, to in json.loads(str(actions))]
                strategy = strategies[row, : len(choices)] if row >= 0 else None
                nodes[tuple(int(step) for step in str(text).split(".") if step)] = Node(
                    int(actor), float(level), choices, strategy)
            return cls(nodes, json.loads(str(saved["meta"])))


def dump(solver: GTOpen, hero: int | None, keep: Iterable[tuple[int, ...]] = (),
         min_probability: float = MIN_PROBABILITY) -> dict[tuple[int, ...], Node]:
    """把求解器里已经解好的打法读出来。

    hero   只存这个座位的打法（其他座位只存有哪些动作，用来对应牌局的进展）；None 表示每个座位都存。
    keep   这些路线不管出现概率多小都要存（均衡表用：对手实际会走、但均衡里几乎不走的路线）。
    """
    keep = set(keep)
    nodes: dict[tuple[int, ...], Node] = {}
    queue = deque([((), 1.0)])
    while queue:
        path, probability = queue.popleft()
        view = solver.preflop_node(list(path))
        if view["kind"] != "action":
            continue  # 终点：有人赢了底池，或者进入翻牌
        actor = view["actor"]
        actions = view["actions"]
        strategy = None
        if (hero is None or actor == hero) and view.get("strategy"):
            strategy = np.array(view["strategy"], dtype=np.float32).reshape(len(actions), 169)
        nodes[path] = Node(actor, max(view["invested"]), [(a["kind"], a["to"]) for a in actions], strategy)
        for index, action in enumerate(actions):
            frequency = action["freq"] or 0.0
            if actor == hero:
                frequency = max(frequency, OWN_FLOOR)
            child = path + (index,)
            if probability * frequency >= min_probability or child in keep:
                queue.append((child, probability * frequency))
    return nodes


# ---------- 生成全部的表 ----------


def build_tables(players: list[str], stats: dict[str, PlayerStats], directory: Path,
                 stacks: dict[str, float] | None = None, hero_stack: float = STACK,
                 log: Callable[[str], None] = print, port: int = 3790) -> None:
    """解出均衡表和 6 个位置的针对表，存到 directory。

    players 是从我的下家开始顺时针的对手名字，stats 是每个对手的统计。
    stacks 是每个对手的筹码（不给就都是 100 个大盲），hero_stack 是我的筹码。
    要用显卡。筹码都相同时整桌均衡只解一次（一两分钟）；不同时每个位置各解一次。
    """
    numbers = {name: hud_stats(stats.get(name)) for name in players}
    missing = [name for name, value in numbers.items() if value is None]
    if missing:
        raise ValueError(f"这些对手的统计不够（少于 {MIN_HANDS} 手）：{missing}")
    stacks = {name: float((stacks or {}).get(name, STACK)) for name in players}
    same = hero_stack == STACK and all(stack == STACK for stack in stacks.values())

    def solve_equilibrium(solver: GTOpen, config: dict) -> None:
        built = solver.preflop_build(config)
        solved = solver.preflop_solve(iterations=1500, target_gap=0.015, timeout=600)
        log(f"均衡：{built['action_nodes']} 个决策点，{solved['seconds']:.0f} 秒，{solved['iterations']} 轮，"
            f"差距合计 {solved['gap']:.4f} 个大盲" + ("" if solved["reached"] else "（没到目标精度，用已经解出的结果）"))

    with GTOpen(port=port) as whole_table, GTOpen(port=port + 1) as one_seat:
        started = time.time()
        if same:
            solve_equilibrium(whole_table, tree_config())
        wanted: set[tuple[int, ...]] = set()
        for hero_position in POSITIONS:
            hero = POSITIONS.index(hero_position)
            seats = seating(hero_position, players)
            config = tree_config([hero_stack if seat == hero else stacks[seats[position]]
                                  for seat, position in enumerate(POSITIONS)])
            if not same:
                log(f"我坐 {hero_position}，各位置的筹码 {config.get('stacks')}")
                solve_equilibrium(whole_table, config)
            # 对手模型是在均衡打法上按统计调整出来的，所以向解过均衡的那个求解器要
            profiles, implied = [None] * len(POSITIONS), {}
            for seat, position in enumerate(POSITIONS):
                if seat != hero:
                    reply = whole_table.preflop_profile(seat, numbers[seats[position]], seats[position])
                    profiles[seat] = reply["profile"]
                    implied[position] = {key: round(value, 1) for key, value in reply["implied"].items()
                                         if isinstance(value, (int, float))}
            step = time.time()
            one_seat.preflop_build(config)
            one_seat.preflop_table(profiles)
            solved = one_seat.preflop_solve(iterations=1500, target_gap=0.01, timeout=300)
            solve_seconds = time.time() - step
            nodes = dump(one_seat, hero)
            meta = {"kind": "exploit", "hero": hero_position, "seating": seats, "config": config,
                    "stats": {name: numbers[name] for name in players}, "implied": implied, "solve": solved}
            Table(nodes, meta).save(directory / f"exploit-{hero_position}.npz")
            log(f"我坐 {hero_position}：求解 {solve_seconds:.0f} 秒（{solved['iterations']} 轮，差距 {solved['gap']:.4f}），"
                f"存了 {len(nodes)} 个决策点，读表 {time.time() - step - solve_seconds:.0f} 秒")
            if same:
                wanted.update(nodes)
            else:
                # 这张牌桌只属于这个位置：均衡表也只存我这个位置的打法
                own = dump(whole_table, hero, keep=nodes, min_probability=EQUILIBRIUM_MIN_PROBABILITY)
                Table(own, {"kind": "equilibrium", "hero": hero_position, "config": config}).save(
                    directory / f"equilibrium-{hero_position}.npz")
                log(f"我坐 {hero_position}：均衡表存了 {len(own)} 个决策点")

        if same:
            step = time.time()
            nodes = dump(whole_table, None, keep=wanted, min_probability=EQUILIBRIUM_MIN_PROBABILITY)
            Table(nodes, {"kind": "equilibrium", "config": tree_config()}).save(directory / "equilibrium.npz")
            unsolved = sum(node.strategy is None for node in nodes.values())
            log(f"均衡表：存了 {len(nodes)} 个决策点（其中 {unsolved} 个求解器没有给打法），读表 {time.time() - step:.0f} 秒")
        log(f"全部用时 {(time.time() - started) / 60:.1f} 分钟，存在 {directory}")


# ---------- 查表 ----------


@dataclass(frozen=True)
class Step:
    """牌局里已经发生的一步，对应到树上。"""

    path: tuple[int, ...]  # 这一步之前走到的决策点
    position: str  # 谁做的
    index: int  # 他选了这个决策点的第几个动作


class PreflopBook:
    """一张牌桌的全部打法表，以及把牌局的进展对应到表上的办法。"""

    def __init__(self, directory: Path) -> None:
        def load(kind: str) -> dict[str, Table]:
            return {position: Table.load(directory / f"{kind}-{position}.npz")
                    for position in POSITIONS if (directory / f"{kind}-{position}.npz").exists()}

        self.exploit = load("exploit")
        # 均衡表：筹码都相同时是一张（每个位置共用），不同时每个位置一张
        self._equilibrium = load("equilibrium")
        if (directory / "equilibrium.npz").exists():
            shared = Table.load(directory / "equilibrium.npz")
            self._equilibrium = {position: shared for position in POSITIONS}
        if len(self._equilibrium) != len(POSITIONS):
            raise FileNotFoundError(f"还没有翻牌前的打法表：{directory}。先运行 python scripts/make_preflop_tables.py")

    def equilibrium(self, hero_position: str) -> Table:
        """我坐这个位置时用的均衡表。"""
        return self._equilibrium[hero_position]

    def node(self, path: tuple[int, ...], hero_position: str) -> Node | None:
        """这个位置在树上是什么样的（有哪些动作）。两种表的树是同一棵，哪张表存了就用哪张。"""
        found = self._equilibrium[hero_position].nodes.get(path)
        if found is None and hero_position in self.exploit:
            found = self.exploit[hero_position].nodes.get(path)
        return found

    def follow(self, history: tuple[Action, ...], hero_position: str) -> tuple[list[Step], tuple[int, ...]] | None:
        """把翻牌前已经发生的动作一个个对应到树上。返回（每一步, 现在走到的决策点）；对不上时返回 None。"""
        steps: list[Step] = []
        path: tuple[int, ...] = ()
        level = 1.0  # 实际牌局里目前要跟到多少（一开始是大盲）
        for action in history:
            if action.street != "翻牌前":
                break
            node = self.node(path, hero_position)
            if node is None or POSITIONS[node.actor] != action.position:
                return None
            index = match(node, action, level)
            if index is None:
                return None
            steps.append(Step(path, action.position, index))
            path += (index,)
            if action.kind == "raise":
                level = action.to_bb
        return steps, path


def match(node: Node, action: Action, level: float) -> int | None:
    """实际发生的一个动作对应这个决策点的第几个动作。level 是这个动作之前实际要跟到多少。"""
    kinds = [kind for kind, _ in node.actions]
    if action.kind != "raise":
        return kinds.index(action.kind) if action.kind in kinds else None
    raises = [i for i, kind in enumerate(kinds) if kind in ("raise", "jam")]
    if not raises:
        return None
    # 实际加到的数和树上的不一定相同：按“是原来的几倍”来比，选最接近的一档（全押也按它押到多少来比）
    target = action.to_bb / level * node.level
    return min(raises, key=lambda i: abs(np.log(node.actions[i][1] / target)))
