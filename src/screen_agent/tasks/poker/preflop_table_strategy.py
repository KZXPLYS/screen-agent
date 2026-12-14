"""翻牌前查表的策略。

翻牌前不再问网络，而是查 GTOpen 提前解好的打法表（见 preflop_table.py）：
    均衡表    不看对手的标准打法
    针对表    按这桌对手的统计解出来的打法
两张表按比例掺在一起（MIX 是针对表占的比例）：相当于每手牌开始时，有 MIX 的可能整手牌按针对表打，
其余时候按均衡表打。MIX 越小，越接近标准打法。

查不到的局面（表里没存、对手的加注额和树上差太多、不是 6 人桌）退回翻牌前网络。
翻牌后和“翻牌网络（看对手）”完全相同，只是我自己的范围改成按表里我的打法来算。
"""

import random
from pathlib import Path

import numpy as np

from ...paths import DATA_DIR
from .flopnet_strategy import FlopNetExploit
from .learn.river import combos
from .preflop_table import CLASS_NAMES, MIN_HANDS, POSITIONS, Node, PreflopBook, Step, Table, hand_class
from .spot import Move, OpponentView, Spot

TABLES = DATA_DIR / "preflop" / "sim_table"


class TablePreflop(FlopNetExploit):
    """翻牌前完全按针对表打。"""

    name = "查表翻牌前（针对）"
    MIX = 1.0  # 针对表占的比例：1 是完全针对，0 是完全按均衡

    def __init__(self, *args, tables: Path | None = None, **kwargs) -> None:
        """tables 是打法表所在的目录；不给就用默认的那套（每人 100 个大盲）。"""
        super().__init__(*args, **kwargs)
        self._book = PreflopBook(tables or TABLES)
        self.table_decisions = 0  # 查表做的翻牌前决定
        self.table_misses = 0  # 表里查不到、退回网络的翻牌前决定
        self.table_gaps = 0  # 完全针对时，针对表里没有、改用均衡表的决定（已经算在查表做的决定里）
        self.table_ranges = 0  # 翻牌时我的范围按表来算的次数

    def counters(self) -> dict[str, float]:
        return {**super().counters(), "查表做的翻牌前决定": self.table_decisions,
                "其中针对表没有、用均衡表的": self.table_gaps,
                "翻牌前退回网络的决定": self.table_misses, "按表算我的范围的翻牌数": self.table_ranges}

    # ---------- 翻牌前 ----------

    def _preflop(self, spot: Spot) -> Move:
        found = self._frequencies(spot) if spot.players == len(POSITIONS) else None
        if found is None:
            self.table_misses += 1
            return super()._preflop(spot)
        self.table_decisions += 1
        node, frequencies = found
        kept = {i: f for i, f in enumerate(frequencies) if f >= self.MIN_FREQUENCY}
        # 按频率随机选；随机数由这个局面决定，所以同一个局面总是选同一个动作
        rng = random.Random(f"{spot.hero_cards}{spot.board}{len(spot.history)}")
        choice = rng.choices(list(kept), list(kept.values()))[0]
        shown = " / ".join(f"{node.actions[i][0]} {f:.0%}" for i, f in enumerate(frequencies) if f >= 0.005)
        return self._to_move(spot, node, choice, f"查表：{shown}")

    def _tables(self, spot: Spot) -> list[tuple[float, Table]]:
        """这手牌用哪几张表、各占多少。"""
        exploit = self._book.exploit.get(spot.position) if self.MIX > 0 else None
        if exploit is not None:
            for position, name in exploit.meta["seating"].items():
                seat = spot.opponent(name)
                # 针对表是给“这几个人这样坐”解的；人不对、位置不对或者我还看不到他的统计，就不能用
                if seat is None or seat.position != position or seat.stats is None or seat.stats.hands < MIN_HANDS:
                    exploit = None
                    break
        equilibrium = self._book.equilibrium(spot.position)
        if exploit is None:
            return [(1.0, equilibrium)]
        tables = [(self.MIX, exploit)]
        if self.MIX < 1:
            tables.append((1 - self.MIX, equilibrium))
        return tables

    def _frequencies(self, spot: Spot) -> tuple[Node, np.ndarray] | None:
        """现在这个决策点上，我这手牌做每个动作的频率。查不到时返回 None。"""
        found = self._book.follow(spot.history, spot.position)
        if found is None:
            return None
        steps, path = found
        node = self._book.node(path, spot.position)
        if node is None or POSITIONS[node.actor] != spot.position:
            return None
        mine = hand_class(spot.hero_cards)
        own = [step for step in steps if step.position == spot.position]
        weighted = np.zeros(len(node.actions))
        plain = np.zeros(len(node.actions))
        for weight, table in self._tables(spot):
            here = self._strategy_at(table, path, spot.position)
            if here is None:
                continue
            # 这张表会不会让我拿着这手牌走到这里：走不到的表，在这里说的话不算数
            reach = 1.0
            for step in own:
                before = self._strategy_at(table, step.path, spot.position)
                if before is not None:
                    reach *= float(before[step.index, mine])
            weighted += weight * reach * here[:, mine]
            plain += weight * here[:, mine]
        if plain.sum() <= 0:
            return None
        if self.MIX >= 1 and path not in self._tables(spot)[0][1].nodes:
            self.table_gaps += 1
        frequencies = weighted if weighted.sum() > 1e-6 else plain
        if spot.min_raise_to_bb is None:  # 按规则不能再加注：想加注的部分改成跟注
            for i, (kind, _) in enumerate(node.actions):
                if kind in ("raise", "jam"):
                    frequencies[i] = 0.0
            if frequencies.sum() <= 0:
                frequencies = np.array([float(kind in ("call", "check")) for kind, _ in node.actions])
        if frequencies.sum() <= 0:
            return None
        return node, frequencies / frequencies.sum()

    def _strategy_at(self, table: Table, path: tuple[int, ...], position: str) -> np.ndarray | None:
        """这张表在这个决策点的打法：[动作, 169 种起手牌]。

        针对表里没有的局面（对手模型认为他们不会这么打，求解器也就没在那里下功夫）用均衡表的；都没有时返回 None。
        """
        for source in (table, self._book.equilibrium(position)):
            node = source.nodes.get(path)
            if node is not None and node.strategy is not None:
                return node.strategy
        return None

    @staticmethod
    def _to_move(spot: Spot, node: Node, choice: int, reason: str) -> Move:
        kind, to = node.actions[choice]
        if kind == "fold":
            # 可以免费看牌时不弃牌（树上不会出现，保险起见）
            return Move("fold" if spot.to_call_bb > 0 else "check", reason=reason)
        if kind in ("check", "call"):
            return Move("call" if spot.to_call_bb > 0 else "check", reason=reason)
        if kind == "jam":
            to = spot.max_raise_to_bb
        elif node.level > 1.0:
            # 再加注：按“是对方的几倍”换算成实际金额，对方加的数和树上不完全一样时也对得上
            to = to / node.level * (spot.bet_bb + spot.to_call_bb)
        return Move("raise", raise_to_bb=min(max(to, spot.min_raise_to_bb), spot.max_raise_to_bb), reason=reason)

    # ---------- 翻牌时我的范围 ----------

    def _preflop_ranges(self, spot: Spot, rival: OpponentView, hero_index: int) -> list[dict[str, float]]:
        ranges = super()._preflop_ranges(spot, rival, hero_index)
        mine = self._own_range(spot)
        if mine is not None:
            ranges[hero_index] = mine
            self.table_ranges += 1
        return ranges

    def _own_range(self, spot: Spot) -> dict[str, float] | None:
        """按表里我的打法，算出“像我这样打到翻牌”的每种起手牌各有多大可能。

        翻牌前有任何一步不是查表决定的，就返回 None，仍然用原来的办法估计。
        """
        if spot.players != len(POSITIONS):
            return None
        found = self._book.follow(spot.history, spot.position)
        if found is None:
            return None
        own: list[Step] = [step for step in found[0] if step.position == spot.position]
        if not own:
            return None
        weights = np.zeros(len(CLASS_NAMES))
        for weight, table in self._tables(spot):
            reach = np.ones(len(CLASS_NAMES))
            for step in own:
                strategy = self._strategy_at(table, step.path, spot.position)
                if strategy is None:
                    reach = None
                    break
                reach = reach * strategy[step.index]
            if reach is not None:
                weights += weight * reach
        if weights.max() <= 0:
            return None
        weights /= weights.max()
        return {combo: float(w) for name, w in zip(CLASS_NAMES, weights) if w > 0 for combo in combos(name)}


class TablePreflopMixed(TablePreflop):
    """以均衡表为主，掺三成针对表。"""

    name = "查表翻牌前（微调）"
    MIX = 0.3


class TablePreflopEquilibrium(TablePreflop):
    """翻牌前完全按均衡表打，不看对手。"""

    name = "查表翻牌前（均衡）"
    MIX = 0.0
