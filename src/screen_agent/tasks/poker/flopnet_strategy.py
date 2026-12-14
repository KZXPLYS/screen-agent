"""翻牌用网络、转牌和河牌用 GTOpen 求解器的策略。

求解器解翻牌要十几秒到几十秒，转牌和河牌只要一两秒。这里把翻牌那一次求解换成训练好的翻牌网络
（learn/flop_policy.py，约 0.1 秒）：
    翻牌    网络一次给出翻牌这条街每个决策点上每手牌的打法；在上面对应已经发生的动作，查我这手牌怎么打。
    转牌    按翻牌实际发生的动作，从网络给的打法推出双方现在还剩哪些牌、各有多大可能，
            把它交给求解器从转牌开始解。之后和 gtopen_strategy.py 完全相同。

其余的事（估计翻牌前的范围、整理对手的统计、把树上的金额换算成实际金额）都沿用 gtopen_strategy.py。
"""

import time

from .gtopen import GTOpenError
from .gtopen_strategy import GTOpenExploit, _Hand
from .learn.flop_data import CARDS, PAIRS, SLOT, combo_id
from .learn.flop_policy import FlopPolicy, FlopSolution, range_weights
from .learn.ranges import is_in_position
from .spot import Move, OpponentView, Spot


class FlopNetExploit(GTOpenExploit):
    """翻牌问网络，转牌和河牌问求解器；对手的统计两边都用。"""

    name = "翻牌网络（看对手）"

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._flop_policy: FlopPolicy | None = None
        self.net_flops = 0  # 用网络算过多少个翻牌
        self.net_seconds = 0.0
        self.net_longest = 0.0
        self.net_decisions = 0  # 其中网络直接做的决定（翻牌上的）

    def counters(self) -> dict[str, float]:
        return {**super().counters(), "网络算的翻牌数": self.net_flops, "网络用时（秒）": self.net_seconds,
                "最长一次网络用时（秒）": self.net_longest, "网络做的决定": self.net_decisions}

    def _solve_and_pick(self, spot: Spot, hand: _Hand) -> Move | None:
        rival = next(o for o in spot.opponents if not o.folded)
        hero_index = 1 if is_in_position(spot.position, rival.position) else 0
        seats = {spot.position: hero_index, rival.position: 1 - hero_index}

        if spot.street == "翻牌":
            if hand.flop is None:
                hand.flop = self._evaluate_flop(hand, spot, rival, hero_index)
            flop: FlopSolution = hand.flop
            if not self._walk(hand, flop, spot, seats):
                return None
            node = flop.nodes.get(flop.path)
            if node is None or node["player"] != hero_index:
                return None  # 树上认为现在不该我行动，说明前面对应错了
            return self._pick_flop(spot, hand, node)

        if hand.street is None:
            # 第一次到转牌：把翻牌走完，从网络的打法推出双方的范围，交给求解器
            if spot.street != "转牌" or hand.flop is None:
                return None
            if not self._walk(hand, hand.flop, spot, seats):
                return None
            reach = hand.flop.reached()
            ranges = [{CARDS[a] + CARDS[b]: float(w) for (a, b), w in zip(PAIRS, reach[p]) if w > 0} for p in (0, 1)]
            self._start_street(hand, spot, rival, hero_index, ranges)
        return super()._solve_and_pick(spot, hand)

    # ---------- 翻牌 ----------

    def _evaluate_flop(self, hand: _Hand, spot: Spot, rival: OpponentView, hero_index: int) -> FlopSolution:
        if self._flop_policy is None:
            self._flop_policy = FlopPolicy()
        pot = spot.pot_bb - spot.bet_bb - rival.bet_bb  # 翻牌开始时的底池
        stack = min(spot.stack_bb + spot.bet_bb, rival.stack_bb + rival.bet_bb)
        if stack < 0.5 or pot <= 0:
            raise GTOpenError("已经没有筹码可打")
        ranges = self._preflop_ranges(spot, rival, hero_index)
        mine = frozenset(spot.hero_cards)
        weights = [range_weights(ranges[p], spot.board, mine if p == hero_index else None, self.MIN_WEIGHT)
                   for p in (0, 1)]
        if min(w.sum() for w in weights) <= 0:
            raise GTOpenError("估计出的范围是空的")
        profile = self._profile(rival) if self.use_profile else None
        stats, trust = profile if profile is not None else (None, None)
        started = time.perf_counter()
        flop = self._flop_policy.evaluate(spot.board, weights, pot, stack, 1 - hero_index,
                                          self._initiative(spot, rival, hero_index), stats, trust)
        seconds = time.perf_counter() - started
        self.net_seconds += seconds
        self.net_longest = max(self.net_longest, seconds)
        self.net_flops += 1
        hand.start_pot, hand.root_put = pot, pot / 2
        return flop

    def _walk(self, hand: _Hand, flop: FlopSolution, spot: Spot, seats: dict[str, int]) -> bool:
        """把翻牌这条街上还没对应过的动作，一个个在网络的树上走过去。对不上时返回 False。"""
        actions = [a for a in spot.history if a.street == "翻牌"]
        bets = {position: 0.0 for position in seats}
        for done, action in enumerate(actions):
            if done >= flop.consumed:
                node = flop.nodes.get(flop.path)
                if node is None or node["player"] != seats.get(action.position):
                    return False
                index = self._match(node, action, hand.start_pot + sum(bets.values()), max(bets.values()),
                                    max(node["put"]) - hand.root_put)
                if index is None:
                    return False
                flop.steps.append((flop.path, SLOT[node["actions"][index]["kind"]]))
                flop.path += str(index)
                flop.consumed += 1
            bets[action.position] = action.to_bb
        return True

    def _pick_flop(self, spot: Spot, hand: _Hand, node: dict) -> Move | None:
        first, second = sorted(spot.hero_cards)
        mine = node["strategy"][combo_id(first + second)]
        can_raise = spot.min_raise_to_bb is not None
        frequencies = {i: float(mine[SLOT[a["kind"]]]) for i, a in enumerate(node["actions"])
                       if can_raise or a["kind"] not in ("bet", "raise")}
        if not frequencies:
            return None
        if sum(frequencies.values()) <= 0:  # 网络只想做一个按规则做不了的动作：在能做的动作里选不花钱的或跟注
            frequencies = {i: float(node["actions"][i]["kind"] in ("check", "call")) for i in frequencies}
        self.net_decisions += 1
        return self._choose(spot, hand, node, frequencies, "翻牌网络：{}")


class FlopNetPostflop(FlopNetExploit):
    """同上，但不看对手的统计：网络和求解器都按均衡打。"""

    name = "翻牌网络"
    use_profile = False

