"""用 GTOpen 求解器做翻牌后决定的策略。

做法（只处理“翻牌时只剩两个人”的底池，其余情况退回规则）：
    1. 翻牌：根据双方翻牌前做过的动作，用翻牌前网络估计各自的范围，交给 GTOpen 从翻牌开始解。
    2. 把这条街已经发生的动作在解出来的树上一步步走到当前决策点，查我手里这手牌各动作的频率。
    3. 到了下一条街：在上一棵树上把上一条街走完、发出新的公共牌，树上此时双方各自还剩哪些牌、
       各有多大可能，就是新的范围；用它和实际的底池、筹码，从这条街重新解一次。

每条街重新解的好处：底池和筹码始终用实际数字；转牌和河牌解得很快，可以用更多的下注尺度。

目前的简化：对手的下注额不在树上时，对应到最接近的那一档（会记录偏差有多大）；
还没有使用对手的统计，打的是均衡打法。
"""

import atexit
import math
import os
import random
import time
from dataclasses import dataclass, field

import numpy as np

from .gtopen import GTOpen, GTOpenError, action_step, card_step
from .handrank import hand_percentile
from .learn.ranges import _CLASSES, RangeEstimator, is_in_position
from .learn.river import combos
from .learn.strategy import LearnedPreflop, PreflopPolicy
from .spot import Action, Move, OpponentView, Spot

_STREETS = ["翻牌", "转牌", "河牌"]
# 169 种起手牌各排在前百分之几（0 最强），顺序和 _CLASSES 一致
_PERCENTILE = np.array([hand_percentile(example[:2], example[2:]) for _, example in _CLASSES])
_KIND_NAMES = {"check": "过牌", "fold": "弃牌", "call": "跟注"}


@dataclass
class _Hand:
    """一手牌里，和求解器之间的进度。"""

    key: tuple
    abandoned: bool = False  # 这手牌后面不再用求解器（对不上树，或者求解出错）
    street: str | None = None  # 现在这棵树是从哪条街开始解的
    start_pot: float = 0.0  # 这条街开始时的实际底池
    root_put: float = 0.0  # 树根处每个人已经投入的数量（树上的金额都包含它）
    path: list[dict] = field(default_factory=list)  # 从树根走到当前位置的路线
    node: dict | None = None  # 当前位置
    consumed: int = 0  # 这条街已经有多少个动作对应到了树上
    flop: object | None = None  # 翻牌是用网络打的时候（flopnet_strategy.py），网络给出的翻牌打法


def rival_floor(vpip: float, narrow: bool) -> float | np.ndarray:
    """估计对手翻牌前的范围时，“网络认为几乎不会这么打”的牌保留的最低可能性。

    对手入池越多（vpip 越高，0 到 1），范围给得越宽。narrow 为 True 时只放宽到他会入池的那部分牌：
    入池率 66% 的人，排在后 34% 的牌仍然按“几乎不会有”算。返回一个数，或者 169 种起手牌各一个数。
    """
    floor = min(0.6, 0.05 + max(0.0, vpip - 0.25) * 1.5)
    return np.where(_PERCENTILE <= vpip, floor, 0.05) if narrow else floor


def _cards(combo: str) -> frozenset:
    return frozenset((combo[:2], combo[2:]))


class GTOpenPostflop(LearnedPreflop):
    """翻牌前听网络的；翻牌后只剩两个人时交给 GTOpen 求解，其余情况沿用基线的规则。"""

    name = "GTOpen 翻牌后"

    # 每条街允许的下注尺度（底池的百分比）和加注尺度（对方下注的倍数）。
    # 翻牌的树最大，只给一种下注尺度，否则显存不够；转牌和河牌给两种。
    MENU = {"翻牌": ("66", "3x"), "转牌": ("33,75", "3x"), "河牌": ("33,75", "3x")}
    # 解到误差低于底池的百分之多少就停
    TARGET = {"翻牌": 1.0, "转牌": 0.5, "河牌": 0.5}
    MIN_WEIGHT = 0.08  # 范围里权重低于这个比例的牌不交给求解器，范围越宽解得越慢
    MIN_FREQUENCY = 0.03  # 频率低于这个数的动作当作不做，避免执行求解误差带来的零星动作

    # 下面几项只在“看对手”时用到
    use_profile = False  # 要不要把对手的统计交给求解器
    vpip_ranges = False  # 估计对手范围时，要不要只放宽到“他的入池率那么多”的牌（见 _preflop_ranges）
    # 交给求解器之前要先解一次（它是在解出的打法上按统计调整的），这一次不用解得很准
    FIRST_TARGET = {"翻牌": 3.0, "转牌": 1.0, "河牌": 1.0}
    MIN_HANDS = 100  # 对手的统计少于这么多手时不用，按均衡打
    MIN_CHANCES = 20  # 某一项统计的机会少于这么多次时，这一项不算数，用相近的一项代替
    TRUST_HALF = 500  # 对手的统计有这么多手时信一半；手数越多信得越多
    FULL_TRUST = 0.95  # 算出来超过这个数就完全相信（完全相信时求解更快）

    def __init__(self, policy: PreflopPolicy | None = None, port: int | None = None) -> None:
        super().__init__(policy)
        self._ranges = RangeEstimator(self._policy)
        # 每个进程用自己的端口，多个进程同时跑时互不干扰
        self._port = port or 3800 + os.getpid() % 150
        self._solver: GTOpen | None = None
        self._hand: _Hand | None = None
        self.solver_decisions = 0  # 用求解器做的决定
        self.fallback_decisions = 0  # 退回规则做的决定
        self.abandoned_hands = 0  # 中途放弃使用求解器的手数
        self.solver_crashes = 0  # 求解器意外退出的次数
        self.solves = 0
        self.solve_seconds = 0.0
        self.street_solves = dict.fromkeys(_STREETS, 0)  # 每条街解了几次、一共多久、最长一次多久
        self.street_seconds = dict.fromkeys(_STREETS, 0.0)
        self.street_longest = dict.fromkeys(_STREETS, 0.0)
        self.slow_solves = 0  # 超过 5 秒的求解次数
        self.profiled_solves = 0  # 其中用了对手统计的次数
        self.last_lock: dict | None = None  # 最近一次按统计固定对手打法的结果（每一项的目标值和实际值），调试用
        self.size_errors: list[float] = []  # 对手的下注额和树上最接近一档的差距（比例）
        atexit.register(self.close)

    # ---------- 对外 ----------

    def close(self) -> None:
        if self._solver is not None:
            self._solver.stop()
            self._solver = None

    def counters(self) -> dict[str, float]:
        return {
            "求解器做的决定": self.solver_decisions,
            "退回规则做的决定": self.fallback_decisions,
            "中途放弃求解器的手数": self.abandoned_hands,
            "求解器意外退出的次数": self.solver_crashes,
            "求解次数": self.solves,
            "其中用了对手统计的次数": self.profiled_solves,
            "求解用时（秒）": self.solve_seconds,
            "下注额对不上的次数": len(self.size_errors),
            "下注额偏差合计": sum(self.size_errors),
            "超过 5 秒的求解次数": self.slow_solves,
            **{f"{street}求解次数": count for street, count in self.street_solves.items()},
            **{f"{street}求解用时（秒）": seconds for street, seconds in self.street_seconds.items()},
            **{f"最长一次{street}求解（秒）": seconds for street, seconds in self.street_longest.items()},
        }

    def _postflop(self, spot: Spot) -> Move:
        move = None
        hand = self._hand_for(spot)
        if self._usable(spot) and not hand.abandoned:
            try:
                move = self._solve_and_pick(spot, hand)
            except GTOpenError:
                move = None
                if self._solver is not None and not self._solver.alive():
                    # 求解器自己退出了（多个进程同时解大的翻牌时显存可能不够）：收拾掉，下一手牌重新启动
                    self.close()
                    self.solver_crashes += 1
            if move is None:
                hand.abandoned = True
                self.abandoned_hands += 1
        if move is None:
            self.fallback_decisions += 1
            return super()._postflop(spot)
        self.solver_decisions += 1
        return move

    # ---------- 一手牌的进度 ----------

    def _hand_for(self, spot: Spot) -> _Hand:
        key = (spot.hero_cards, spot.board[:3])
        if self._hand is None or self._hand.key != key:
            self._hand = _Hand(key)
        return self._hand

    @staticmethod
    def _usable(spot: Spot) -> bool:
        """翻牌前网络只学过 6 人桌；求解器只解两人底池，所以要求翻牌时就只剩两个人。"""
        folded_preflop = sum(a.street == "翻牌前" and a.kind == "fold" for a in spot.history)
        return spot.players == 6 and folded_preflop == spot.players - 2 and spot.active_opponents() == 1

    def _solve_and_pick(self, spot: Spot, hand: _Hand) -> Move | None:
        rival = next(o for o in spot.opponents if not o.folded)
        hero_index = 1 if is_in_position(spot.position, rival.position) else 0  # 0 先行动，1 后行动
        seats = {spot.position: hero_index, rival.position: 1 - hero_index}

        if hand.street is None:
            if spot.street != "翻牌":
                return None
            self._start_street(hand, spot, rival, hero_index, self._preflop_ranges(spot, rival, hero_index))
        elif hand.street != spot.street:
            if _STREETS.index(spot.street) != _STREETS.index(hand.street) + 1:
                return None
            # 在上一棵树上把上一条街走完，发出新的公共牌，读出双方现在的范围
            if not self._advance(hand, spot, seats) or hand.node["node_type"] != "chance":
                return None
            after_card = self._solver.node(hand.path + [card_step(spot.board[-1])])
            ranges = [self._reached(after_card["players"][p]["hands"], spot.board) for p in (0, 1)]
            self._start_street(hand, spot, rival, hero_index, ranges)

        if not self._advance(hand, spot, seats):
            return None
        node = hand.node
        if node["node_type"] != "action" or node["player"] != hero_index:
            return None  # 树上认为现在不该我行动，说明前面对应错了
        return self._pick(spot, hand, node, hero_index)

    # ---------- 范围 ----------

    def _preflop_ranges(self, spot: Spot, rival: OpponentView, hero_index: int) -> list[dict[str, float]]:
        """根据双方翻牌前的动作估计范围。对手入池越多，范围给得越宽（和河牌模型用的办法相同）。"""
        floor: float | np.ndarray = 0.05
        if rival.stats is not None and rival.stats.hands >= 30 and rival.stats.vpip is not None:
            floor = rival_floor(rival.stats.vpip, self.vpip_ranges)

        def build(position: str, floor: float | np.ndarray) -> dict[str, float]:
            by_class = self._ranges.preflop_weights(spot.history, position, floor)
            return {combo: float(weight) for (name, _), weight in zip(_CLASSES, by_class) for combo in combos(name)}

        ranges = [{}, {}]
        ranges[hero_index] = build(spot.position, 0.05)
        ranges[1 - hero_index] = build(rival.position, floor)
        return ranges

    @staticmethod
    def _reached(hands: list[dict], board: tuple[str, ...]) -> dict[str, float]:
        """树上某个位置，一方还可能拿着的每手牌 -> 可能性（原来的权重 × 按他的打法走到这里的概率）。

        求解器给的 reach 已经乘过范围权重（翻牌开始时 reach 就等于 weight），所以直接用，不能再乘一次。
        2026-12-13 之前这里多乘了一次权重，推出的转牌、河牌范围偏窄。
        """
        taken = set(board)
        return {h["combo"]: h["reach"] for h in hands if not (_cards(h["combo"]) & taken)}

    def _range_text(self, weights: dict[str, float], board: tuple[str, ...], must_have: frozenset | None) -> str:
        """写成 GTOpen 的范围格式。must_have 是我自己的牌：它必须在我的范围里，否则查不到。"""
        taken = set(board)
        usable = {c: w for c, w in weights.items() if not (_cards(c) & taken)}
        top = max(usable.values(), default=0.0)
        if top <= 0:
            raise GTOpenError("估计出的范围是空的")
        parts = []
        for combo, weight in usable.items():
            share = weight / top
            if must_have is not None and _cards(combo) == must_have:
                share = max(share, self.MIN_WEIGHT)
            if share >= self.MIN_WEIGHT:
                parts.append(f"{combo}:{share:.3f}")
        if must_have is not None and not any(_cards(c) == must_have for c in usable):
            first, second = sorted(must_have)
            parts.append(f"{first}{second}:{self.MIN_WEIGHT:.3f}")
        return ",".join(parts)

    # ---------- 求解 ----------

    def _start_street(self, hand: _Hand, spot: Spot, rival: OpponentView, hero_index: int,
                      ranges: list[dict[str, float]]) -> None:
        """从 spot 所在的这条街开始，用实际的底池和筹码解一棵新的树。"""
        if self._solver is None:
            self._solver = GTOpen(self._port)
            self._solver.start()
        pot = spot.pot_bb - spot.bet_bb - rival.bet_bb  # 这条街开始时的底池
        stack = min(spot.stack_bb + spot.bet_bb, rival.stack_bb + rival.bet_bb)  # 筹码较少的一方决定能打多大
        if stack < 0.5 or pot <= 0:
            raise GTOpenError("已经没有筹码可打")
        mine = frozenset(spot.hero_cards)
        texts = [self._range_text(ranges[p], spot.board, mine if p == hero_index else None) for p in (0, 1)]
        bet, raise_ = self.MENU[spot.street]
        self._solver.build("".join(spot.board), texts[0], texts[1], pot=pot, stack=stack, bet=bet, raise_=raise_)
        profile = self._profile(rival) if self.use_profile else None
        if profile is None:
            result = self._solver.solve(target_pct=self.TARGET[spot.street], max_iterations=400, timeout=180)
            seconds = result["seconds"]
        else:
            # 先粗解一次，再把对手的打法按统计固定住，然后重新解：这时我的打法就是针对这个对手的
            started = time.perf_counter()
            self._solver.solve(target_pct=self.FIRST_TARGET[spot.street], max_iterations=200, timeout=180)
            stats, trust = profile
            self.last_lock = self._solver.lock_profile(
                1 - hero_index, stats, self._initiative(spot, rival, hero_index), rival.name)
            if trust is not None:
                self._solver.set_trust(trust)
            self._solver.solve(target_pct=self.TARGET[spot.street], max_iterations=400, timeout=180)
            seconds = time.perf_counter() - started
            self.profiled_solves += 1
        self.solves += 1
        self.solve_seconds += seconds
        self.street_solves[spot.street] += 1
        self.street_seconds[spot.street] += seconds
        self.street_longest[spot.street] = max(self.street_longest[spot.street], seconds)
        self.slow_solves += seconds > 5
        hand.street, hand.start_pot = spot.street, pot
        hand.path, hand.consumed = [], 0
        hand.node = self._solver.node([])
        hand.root_put = hand.node["put"][0]

    # ---------- 对手的统计 ----------

    def _profile(self, rival: OpponentView) -> tuple[dict, float | None] | None:
        """把对手的统计整理成求解器要的格式：(统计, 信多少)。统计太少时返回 None，按均衡打。"""
        s = rival.stats
        if s is None or s.hands < self.MIN_HANDS:
            return None

        def pct(rate, fallback: float | None) -> float | None:
            if rate.value is not None and rate.chances >= self.MIN_CHANCES:
                return rate.value * 100
            return fallback

        streets = (s.flop, s.turn, s.river)
        raise_bet = pct(s.raise_vs_bet, None)
        if raise_bet is None:
            return None
        fold, bet = [], []
        for street in streets:
            # 这条街的样本不够时，用上一条街的数字
            fold.append(pct(street.fold_to_bet, fold[-1] if fold else None))
            # “有主动权时的下注率”样本不够时（例如从不加注的人几乎没有主动权），用“没人下注时的下注率”
            bet.append(pct(street.bet_initiative, pct(street.open_bet, bet[-1] if bet else None)))
        if None in fold or None in bet:
            return None
        without = pct(s.stab, pct(s.lead, None))  # 没有主动权时的下注率
        if without is None:
            return None
        stats = {
            "cbet": bet, "fold_to_bet": fold, "raise_bet": raise_bet,
            "donk": without, "lead": pct(s.lead, without), "stab": pct(s.stab, without), "bet_size": "max",
        }
        if s.bet_size_pct is not None and s.bet_size_count >= self.MIN_CHANCES:
            stats["bet_pct"] = s.bet_size_pct
        trust = s.hands / (s.hands + self.TRUST_HALF)
        return stats, (None if trust >= self.FULL_TRUST else trust)

    @staticmethod
    def _initiative(spot: Spot, rival: OpponentView, hero_index: int) -> int | None:
        """这条街开始时谁有主动权（之前最后一个下注或加注的人）：0、1，或者没有人。"""
        streets = ["翻牌前"] + _STREETS
        earlier = set(streets[: streets.index(spot.street)])
        last = next((a for a in reversed(spot.history) if a.street in earlier and a.kind == "raise"), None)
        if last is None:
            return None
        if last.position == spot.position:
            return hero_index
        return 1 - hero_index if last.position == rival.position else None

    # ---------- 在树上走 ----------

    def _advance(self, hand: _Hand, spot: Spot, seats: dict[str, int]) -> bool:
        """把 hand.street 这条街上还没对应过的动作，一个个在树上走过去。对不上时返回 False。"""
        actions = [a for a in spot.history if a.street == hand.street]
        bets = {position: 0.0 for position in seats}  # 每个人这条街已经下注的数量
        for done, action in enumerate(actions):
            if done >= hand.consumed:
                node = hand.node
                if node["node_type"] != "action" or node["player"] != seats.get(action.position):
                    return False
                index = self._match(node, action, hand.start_pot + sum(bets.values()), max(bets.values()),
                                    max(node["put"]) - hand.root_put)
                if index is None:
                    return False
                hand.path.append(action_step(index))
                hand.node = self._solver.node(hand.path)
                hand.consumed += 1
            bets[action.position] = action.to_bb
        return True

    def _match(self, node: dict, action: Action, pot_before: float, level_before: float,
               tree_level: float) -> int | None:
        """实际发生的一个动作，对应树上这个位置的第几个动作。

        pot_before 和 level_before 是这个动作之前的实际底池和这条街的最高下注额；
        tree_level 是树上这个位置这条街的最高下注额。
        """
        choices = node["actions"]
        if action.kind in ("check", "call"):
            return next((i for i, a in enumerate(choices) if a["kind"] == action.kind), None)
        if action.kind != "raise":
            return None
        # 下注按“占底池的比例”比较，加注按“是对方下注的几倍”比较，这样实际金额和树上略有出入也能对应
        sized = [(i, a) for i, a in enumerate(choices) if a["kind"] in ("bet", "raise")]
        if not sized:
            return None
        if level_before > 0 and tree_level > 0:
            actual = action.to_bb / level_before
            relative = [(i, a["amount"] / tree_level) for i, a in sized]
        else:
            actual = action.to_bb / pot_before
            relative = [(i, a["amount"] / node["pot"]) for i, a in sized]
        index, nearest = min(relative, key=lambda item: abs(math.log(max(item[1], 1e-9) / max(actual, 1e-9))))
        gap = abs(nearest / actual - 1)
        if gap > 0.02:
            self.size_errors.append(gap)
        return index

    # ---------- 选动作 ----------

    def _pick(self, spot: Spot, hand: _Hand, node: dict, hero_index: int) -> Move | None:
        mine = frozenset(spot.hero_cards)
        row = next((h for h in node["players"][hero_index]["hands"] if _cards(h["combo"]) == mine), None)
        if row is None or row["eq"] is None or row["ev"] is None:
            # 没有胜率：按估计的范围，对手不可能拿着任何一手牌走到这里（例如他剩下的牌都和我的牌冲突）。
            # 这时求解器对这手牌给不出有意义的打法，这手牌后面改用规则。
            return None
        choices = node["actions"]
        can_raise = spot.min_raise_to_bb is not None
        allowed = [i for i, a in enumerate(choices) if can_raise or a["kind"] not in ("bet", "raise")]
        if not allowed:
            return None

        frequencies = {i: row["strategy"][i] for i in allowed}
        if row["reach"] < 1e-3 or sum(frequencies.values()) <= 0:  # reach 已经含范围权重
            # 求解器认为我拿这手牌几乎不会走到这里，这时它给的频率没有意义，改成选期望收益最高的动作
            best = max(allowed, key=lambda i: row["evs"][i])
            frequencies = {i: float(i == best) for i in allowed}
        return self._choose(spot, hand, node, frequencies,
                            f"GTOpen：{{}}；胜率 {row['eq']:.0%}，期望收益 {row['ev']:.1f}bb")

    def _choose(self, spot: Spot, hand: _Hand, node: dict, frequencies: dict[int, float], reason: str) -> Move:
        """按频率选一个动作，并把树上的金额换算成实际金额。

        frequencies 是 这个决策点的第几个动作 -> 频率；reason 里的 {} 会换成各动作的频率。
        """
        choices = node["actions"]
        kept = {i: f for i, f in frequencies.items() if f >= self.MIN_FREQUENCY} or frequencies

        # 按频率随机选；随机数由这个局面决定，所以同一个局面总是选同一个动作
        rng = random.Random(f"{spot.hero_cards}{spot.board}{len(spot.history)}")
        choice = rng.choices(list(kept), list(kept.values()))[0]
        reason = reason.format(" / ".join(f"{choices[i]['label']} {f:.0%}" for i, f in frequencies.items()))

        action = choices[choice]
        if action["kind"] == "fold":
            return Move("fold", reason=reason)
        if action["kind"] in ("check", "call"):
            return Move("call" if spot.to_call_bb > 0 else "check", reason=reason)
        # 把树上的金额换算成实际金额：下注按占底池的比例，加注按对方下注的倍数
        tree_level = max(node["put"]) - hand.root_put  # 树上这条街目前的最高下注额
        if action["label"].startswith("All-in"):
            to = spot.max_raise_to_bb
        elif action["kind"] == "raise" and tree_level > 0:
            to = action["amount"] / tree_level * (spot.bet_bb + spot.to_call_bb)
        else:
            to = spot.bet_bb + action["amount"] / node["pot"] * spot.pot_bb
        return Move("raise", raise_to_bb=min(max(to, spot.min_raise_to_bb), spot.max_raise_to_bb), reason=reason)


class GTOpenExploit(GTOpenPostflop):
    """和 GTOpenPostflop 一样，但把对手的统计交给求解器：解出来的是针对这个对手的打法，而不是均衡打法。

    对手的统计越多，信得越多；统计很少时和均衡打法相同。
    """

    name = "GTOpen 翻牌后（看对手）"
    use_profile = True
