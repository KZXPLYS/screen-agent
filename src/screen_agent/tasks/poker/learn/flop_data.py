"""翻牌数据：把一个翻牌局面交给 GTOpen 求解，取出翻牌这条街每个决策点上每手牌的打法。

翻牌模型要代替的是“翻牌这一次求解”。实战里求解之后要用到两样东西：
    1. 我手里这手牌在当前决策点各动作的频率；
    2. 双方每一手牌在翻牌每个决策点的频率——打到转牌时，要靠它推出双方还剩哪些牌。
所以每个局面存的是：翻牌这条街的全部决策点（最多 10 个），每个点上行动方每一手牌的频率。

一个局面由这几样东西决定，它们也就是模型将来的输入：
    公共牌、底池、筹码、双方翻牌前的范围、谁有主动权、对手的统计（没有统计时解的是均衡打法）。
求解的做法和 gtopen_strategy.py 里实战时完全相同（同样的下注尺度、同样的精度、同样的“先粗解、交统计、再解”）。
"""

import random
import time

import numpy as np

from ..gtopen import GTOpen, GTOpenError, action_step
from ..gtopen_strategy import GTOpenExploit, rival_floor
from ..spot import Action
from .ranges import _CARD_INDEX, _CLASSES
from .river import combos

CARDS = sorted(_CARD_INDEX, key=_CARD_INDEX.get)  # 52 张牌，按编号排列
PAIRS = [(a, b) for a in range(52) for b in range(a + 1, 52)]  # 1326 手牌，每手是两张牌的编号
_COMBO_ID = {pair: i for i, pair in enumerate(PAIRS)}

# 每个决策点的动作归到三个位置上：0 弃牌，1 过牌或跟注，2 下注或加注（包括全押）
SLOT = {"fold": 0, "check": 1, "call": 1, "bet": 2, "raise": 2}

# 对手统计存成一行数字的顺序（百分数；没有统计的局面整行是 -1，单独一项没有时那一项是 -1）
PROFILE_FIELDS = ("cbet_flop", "cbet_turn", "cbet_river", "fold_flop", "fold_turn", "fold_river",
                  "raise_bet", "lead", "stab", "bet_pct")

MAX_VRAM_MB = 28000  # 建树后估计的显存超过这个数就跳过，避免求解器因为显存不够退出


def combo_id(combo: str) -> int:
    """"AsKd" 这样的写法 -> 0 到 1325 的编号（两张牌的先后不影响）。"""
    a, b = sorted((_CARD_INDEX[combo[:2]], _CARD_INDEX[combo[2:]]))
    return _COMBO_ID[(a, b)]


def random_profile(rng: random.Random) -> dict | None:
    """随机造一份对手统计（GTOpen 的 profile_locks 要的格式）。约七分之一的局面返回 None，解均衡打法。

    用两个随机的倾向带出各项数字，这样同一个对手的各项统计是相关的，像真人一样：
        攻击性      越高，有没有主动权时都下注越多，加注也越多；一成的对手完全不下注（跟注站那一类）
        不愿意弃牌  越高，面对下注弃牌越少
    """
    if rng.random() < 0.15:
        return None
    passive = rng.random() < 0.10
    aggression = 0.0 if passive else rng.random()
    sticky = rng.random()

    def near(center: float, spread: float, low: float = 0.0, high: float = 95.0) -> float:
        return round(min(high, max(low, rng.gauss(center, spread))), 1)

    if passive:
        cbet, raise_bet, lead, stab = [0.0, 0.0, 0.0], 0.0, 0.0, 0.0
    else:
        cbet = [near(10 + 70 * aggression, 10)]
        cbet.append(near(cbet[0] - 3, 8))
        cbet.append(near(cbet[1] - 3, 8))
        raise_bet = near(3 + 20 * aggression, 4, high=45)
        lead = near(65 * aggression, 12, high=85)
        stab = near(5 + 55 * aggression, 12, high=85)
    fold = [near(65 - 60 * sticky, 8, low=2, high=85)]
    fold.append(near(fold[0], 6, low=2, high=85))
    fold.append(near(fold[1] + 3, 6, low=2, high=85))
    stats = {"cbet": cbet, "fold_to_bet": fold, "raise_bet": raise_bet,
             "donk": stab, "lead": lead, "stab": stab, "bet_size": "max"}
    if not passive and rng.random() < 0.7:
        stats["bet_pct"] = round(rng.uniform(33, 100), 1)
    return stats


def profile_row(stats: dict | None) -> list[float]:
    if stats is None:
        return [-1.0] * len(PROFILE_FIELDS)
    return [*stats["cbet"], *stats["fold_to_bet"], stats["raise_bet"], stats["lead"], stats["stab"],
            stats.get("bet_pct", -1.0)]


class FlopSolver:
    """解翻牌局面并取出数据。用完要 close()。"""

    def __init__(self, port: int = 3960) -> None:
        self._helper = GTOpenExploit()  # 只借用它估计范围、把范围写成文字的办法，以及各项求解设置
        self._port = port
        self._solver: GTOpen | None = None
        self.restarts = 0

    def close(self) -> None:
        if self._solver is not None:
            self._solver.stop()
            self._solver = None

    def class_weights(self, scenario: dict, vpip: float, narrow: bool) -> np.ndarray:
        """按翻牌前的过程估计双方的范围：[先行动的一方, 后行动的一方]，各 169 种起手牌的权重。"""
        history = tuple(Action("翻牌前", "", position, kind, to) for position, kind, to in scenario["preflop"])
        estimate = self._helper._ranges.preflop_weights
        weights = np.zeros((2, len(_CLASSES)))
        hero = scenario["hero_index"]
        weights[hero] = estimate(history, scenario["hero_position"], 0.05)
        weights[1 - hero] = estimate(history, scenario["rival_position"], rival_floor(vpip, narrow))
        return weights

    @staticmethod
    def initiative(scenario: dict) -> int | None:
        """翻牌开始时谁有主动权（翻牌前最后一个加注的人）：0、1，或者没有人。"""
        last = next((position for position, kind, _ in reversed(scenario["preflop"]) if kind == "raise"), None)
        if last == scenario["hero_position"]:
            return scenario["hero_index"]
        return 1 - scenario["hero_index"] if last == scenario["rival_position"] else None

    def solve(self, scenario: dict, board: tuple[str, ...], vpip: float, narrow: bool, profile: dict | None) -> dict:
        """解一个翻牌局面，返回这个局面的全部数据。局面解不了时抛出 GTOpenError。"""
        if self._solver is None:
            self._solver = GTOpen(self._port)
            self._solver.start()
        solver = self._solver
        try:
            return self._solve(solver, scenario, board, vpip, narrow, profile)
        except GTOpenError:
            if not solver.alive():  # 求解器自己退出了：关掉，下一个局面重新启动
                self.close()
                self.restarts += 1
            raise

    def _solve(self, solver: GTOpen, scenario: dict, board: tuple[str, ...], vpip: float, narrow: bool,
               profile: dict | None) -> dict:
        helper = self._helper
        weights = self.class_weights(scenario, vpip, narrow)
        texts = []
        for seat in (0, 1):
            by_combo = {c: float(w) for (name, _), w in zip(_CLASSES, weights[seat]) for c in combos(name)}
            texts.append(helper._range_text(by_combo, board, None))
        bet, raise_ = helper.MENU["翻牌"]
        started = time.perf_counter()
        info = solver.build("".join(board), texts[0], texts[1], pot=scenario["pot"], stack=scenario["stack"],
                            bet=bet, raise_=raise_)
        if info["vram_mb"] > MAX_VRAM_MB:
            raise GTOpenError(f"这个局面估计要 {info['vram_mb']:.0f} MB 显存，跳过")
        rival = 1 - scenario["hero_index"]
        lock_gap = 0.0
        if profile is None:
            result = solver.solve(target_pct=helper.TARGET["翻牌"], max_iterations=400, timeout=180)
        else:
            solver.solve(target_pct=helper.FIRST_TARGET["翻牌"], max_iterations=200, timeout=180)
            lock = solver.lock_profile(rival, profile, self.initiative(scenario), "对手")
            # 每一项统计的目标值和实际调到的值差多少（百分点），取最大的一项
            lock_gap = max((abs(r["target"] - r["achieved"]) for r in lock.get("rows", [])
                            if r.get("target") is not None and r.get("achieved") is not None), default=0.0)
            result = solver.solve(target_pct=helper.TARGET["翻牌"], max_iterations=400, timeout=180)
        solve_seconds = time.perf_counter() - started

        nodes = []
        self._walk(solver, [], solver.node([]), nodes)
        return {
            "weights": weights, "nodes": nodes, "lock_gap": lock_gap,
            "hands": (info["hands_oop"], info["hands_ip"]), "tree_nodes": info["nodes"], "vram_mb": info["vram_mb"],
            "iterations": result["iterations"], "exploit_pct": result["exploit_pct"],
            "solve_seconds": solve_seconds, "seconds": time.perf_counter() - started,
        }

    def _walk(self, solver: GTOpen, path: list[int], node: dict, out: list[dict]) -> None:
        """从 node 往下走遍翻牌这条街的决策点（走到发转牌或有人弃牌为止）。"""
        if node["node_type"] != "action":
            return
        player = node["player"]
        strategy = np.zeros((len(PAIRS), 3), dtype=np.float32)
        evs = np.zeros((len(PAIRS), 3), dtype=np.float32)
        ev = np.zeros(len(PAIRS), dtype=np.float32)
        eq = np.full(len(PAIRS), -1.0, dtype=np.float32)  # -1 表示求解器没有给出胜率
        # 双方每手牌走到这里的可能性（范围权重 × 打法）。求解器给的 reach 已经乘过范围权重
        reach = np.zeros((2, len(PAIRS)), dtype=np.float32)
        slots = [SLOT[a["kind"]] for a in node["actions"]]
        if len(set(slots)) != len(slots):
            raise GTOpenError(f"这个决策点有两个同类动作，存不下：{[a['label'] for a in node['actions']]}")
        for seat in (0, 1):
            for hand in node["players"][seat]["hands"]:
                index = combo_id(hand["combo"])
                reach[seat, index] = hand["reach"]
                if seat != player:
                    continue
                strategy[index, slots] = hand["strategy"]
                evs[index, slots] = hand["evs"]
                if hand["ev"] is not None:
                    ev[index] = hand["ev"]
                if hand["eq"] is not None:
                    eq[index] = hand["eq"]
        bets = [a for a in node["actions"] if a["kind"] in ("bet", "raise")]
        available = np.zeros(3, dtype=bool)
        available[slots] = True
        out.append({
            "path": "".join(map(str, path)), "player": player, "pot": node["pot"], "put": node["put"],
            "available": available, "bet_to": bets[0]["amount"] if bets else 0.0,
            "allin": bool(bets) and bets[0]["label"].startswith("All-in"),
            "strategy": strategy, "evs": evs, "ev": ev, "eq": eq, "reach": reach,
        })
        for index in range(len(node["actions"])):
            step = path + [index]
            self._walk(solver, step, solver.node([action_step(i) for i in step]), out)


def pack(spots: list[dict]) -> dict[str, np.ndarray]:
    """把若干个局面的数据拼成可以存盘的数组。带 node_ 前缀的每个决策点一行，其余每个局面一行。"""
    nodes = [(i, n) for i, s in enumerate(spots) for n in s["nodes"]]
    return {
        "index": np.array([s["index"] for s in spots], dtype=np.int32),
        "scenario": np.array([s["scenario"] for s in spots], dtype=np.int32),
        "board": np.array([[_CARD_INDEX[c] for c in s["board"]] for s in spots], dtype=np.int8),
        "pot": np.array([s["pot"] for s in spots], dtype=np.float32),
        "stack": np.array([s["stack"] for s in spots], dtype=np.float32),
        "rival_seat": np.array([s["rival_seat"] for s in spots], dtype=np.int8),
        "initiative": np.array([s["initiative"] for s in spots], dtype=np.int8),  # -1 表示没有人有主动权
        "vpip": np.array([s["vpip"] for s in spots], dtype=np.float32),
        "narrow": np.array([s["narrow"] for s in spots], dtype=bool),
        "profile": np.array([s["profile"] for s in spots], dtype=np.float32),
        "weights": np.array([s["weights"] for s in spots], dtype=np.float32),  # [局面, 座位, 169 种起手牌]
        "hands": np.array([s["hands"] for s in spots], dtype=np.int16),
        "tree_nodes": np.array([s["tree_nodes"] for s in spots], dtype=np.int32),
        "vram_mb": np.array([s["vram_mb"] for s in spots], dtype=np.float32),
        "iterations": np.array([s["iterations"] for s in spots], dtype=np.int32),
        "exploit_pct": np.array([s["exploit_pct"] for s in spots], dtype=np.float32),
        "lock_gap": np.array([s["lock_gap"] for s in spots], dtype=np.float32),
        "solve_seconds": np.array([s["solve_seconds"] for s in spots], dtype=np.float32),
        "seconds": np.array([s["seconds"] for s in spots], dtype=np.float32),
        "node_spot": np.array([i for i, _ in nodes], dtype=np.int32),  # 这个决策点属于上面第几个局面
        "node_path": np.array([n["path"] for _, n in nodes]),  # 从翻牌开始依次选了第几个动作，例如 "01"
        "node_player": np.array([n["player"] for _, n in nodes], dtype=np.int8),
        "node_pot": np.array([n["pot"] for _, n in nodes], dtype=np.float32),
        "node_put": np.array([n["put"] for _, n in nodes], dtype=np.float32),
        "node_available": np.array([n["available"] for _, n in nodes], dtype=bool),
        "node_bet_to": np.array([n["bet_to"] for _, n in nodes], dtype=np.float32),
        "node_allin": np.array([n["allin"] for _, n in nodes], dtype=bool),
        "node_strategy": np.array([n["strategy"] for _, n in nodes], dtype=np.float16),  # [决策点, 1326 手牌, 3]
        "node_evs": np.array([n["evs"] for _, n in nodes], dtype=np.float32),
        "node_ev": np.array([n["ev"] for _, n in nodes], dtype=np.float32),
        "node_eq": np.array([n["eq"] for _, n in nodes], dtype=np.float16),
        "node_reach": np.array([n["reach"] for _, n in nodes], dtype=np.float32),  # [决策点, 座位, 1326 手牌]
        "reach_fixed": np.array(True),  # 见 read_raw
    }


def read_raw(path) -> dict[str, np.ndarray]:
    """读一个数据文件，返回 pack 存下的那些数组。读数据都走这里，不要直接 np.load。

    2026-12-13 之前生成的文件（没有 reach_fixed 这一项）里，node_reach 多乘了一次范围权重：
    存的是 权重² × 打法，应该是 权重 × 打法。翻牌开始时打法那一项是 1，所以开根号就是权重，除回去即可。
    每手牌的打法（node_strategy）不受影响。
    """
    with np.load(path) as data:
        out = {key: data[key] for key in data.files}
    if "reach_fixed" not in out:
        root = {int(spot): node for node, (spot, route) in enumerate(zip(out["node_spot"], out["node_path"]))
                if route == ""}
        weight = np.sqrt(out["node_reach"][[root[int(spot)] for spot in out["node_spot"]]])
        out["node_reach"] = np.divide(out["node_reach"], weight, out=np.zeros_like(weight), where=weight > 0)
    out.pop("reach_fixed", None)
    return out
