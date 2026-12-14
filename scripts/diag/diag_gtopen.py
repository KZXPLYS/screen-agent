"""诊断：GTOpen 翻牌后 为什么比 规则 少赢。

和 scripts/sim_match.py 打完全相同的牌（同样的种子、同样的对手），但把每一手的结果和动作记录、
以及求解器每一次决定的细节都存下来，供 diag_analyze.py 逐手对比。

用法：python diag_gtopen.py <输出目录> <场数> <每场手数> <进程数>
"""

import json
import multiprocessing
import sys
import time
from pathlib import Path

sys.path.insert(0, r"D:\Projects\Claude\scripts")

import sim_match  # noqa: E402
from screen_agent.tasks.poker.engine import Player, play_hand  # noqa: E402
from screen_agent.tasks.poker.gtopen_strategy import GTOpenPostflop, _cards  # noqa: E402
from screen_agent.tasks.poker.stats import StatsTracker  # noqa: E402


class Logged(GTOpenPostflop):
    """和 GTOpenPostflop 的决定完全相同，只是多记录。"""

    def __init__(self) -> None:
        super().__init__()
        self.hand_index = -1
        self.decisions: list[dict] = []
        self.solve_log: list[dict] = []

    def _start_street(self, hand, spot, rival, hero_index, ranges) -> None:
        before, start, locks_before = self.solve_seconds, time.perf_counter(), self.profiled_solves
        try:
            super()._start_street(hand, spot, rival, hero_index, ranges)
        finally:
            profiled = self.profiled_solves > locks_before
            self.solve_log.append({
                "hand": self.hand_index, "street": spot.street, "rival": rival.name,
                "solve": self.solve_seconds - before, "wall": time.perf_counter() - start,
                "combos": [sum(w > 0 for w in r.values()) for r in ranges],
                "pot": spot.pot_bb - spot.bet_bb - rival.bet_bb,
                "profiled": profiled,
                "lock": self.last_lock if profiled else None,
                "profile": self._profile(rival) if profiled else None,
                "initiative": self._initiative(spot, rival, hero_index),
            })

    def _pick(self, spot, hand, node, hero_index):
        move = super()._pick(spot, hand, node, hero_index)
        mine = frozenset(spot.hero_cards)
        row = next((h for h in node["players"][hero_index]["hands"] if _cards(h["combo"]) == mine), None)
        rival = next(o for o in spot.opponents if not o.folded)
        self.decisions.append({
            "hand": self.hand_index, "street": spot.street, "rival": rival.name, "in_position": hero_index == 1,
            "cards": list(spot.hero_cards), "board": list(spot.board),
            "pot": spot.pot_bb, "to_call": spot.to_call_bb, "stack": spot.stack_bb, "bet": spot.bet_bb,
            "tree_pot": node["pot"], "labels": [a["label"] for a in node["actions"]],
            "strategy": row["strategy"] if row else None, "evs": row["evs"] if row else None,
            "ev": row["ev"] if row else None, "eq": row["eq"] if row else None,
            # 求解器的 reach 已经含范围权重。data/diag 里已有的记录是按旧写法（多乘了一次权重）存的
            "reach": row["reach"] if row else None,
            "move": move.kind if move else None, "to": move.raise_to_bb if move else None,
        })
        return move


class LoggedExploit(Logged):
    name = "GTOpen 翻牌后（看对手）"
    use_profile = True


def run(task):
    kind, session, hands, out_dir, hud = task
    import torch

    torch.set_num_threads(1)
    strategy = {"gtopen": Logged, "exploit": LoggedExploit, "rules": sim_match.learned_preflop}[kind]()
    solver = kind != "rules"
    players = [Player("测试位", strategy)] + sim_match.opponents()
    stats = StatsTracker()
    if hud:
        stats.merge(json.loads(Path(hud).read_text(encoding="utf-8")), skip=("测试位",))
    records = []
    path = Path(out_dir) / f"{kind}_s{session}.json"

    def dump() -> None:
        data = {"kind": kind, "session": session, "hands": records}
        if solver:
            data.update(decisions=strategy.decisions, solves=strategy.solve_log, counters=strategy.counters())
        path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    start = time.perf_counter()
    try:
        for hand in range(hands):
            if solver:
                strategy.hand_index = hand
            result = play_hand(players, button=hand % len(players), seed=session * 100_003 + hand, stats=stats)
            records.append({
                "payoff": result.payoffs_bb[0], "illegal": result.illegal_moves, "showdown": result.showdown,
                "history": [[a.street, a.name, a.position, a.kind, a.to_bb] for a in result.history],
            })
            if (hand + 1) % 250 == 0:
                dump()
    finally:
        if hasattr(strategy, "close"):
            strategy.close()
        dump()
    return kind, session, len(records), time.perf_counter() - start


def main() -> None:
    out_dir, sessions, hands, workers = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    kinds = sys.argv[5].split(",") if len(sys.argv) > 5 else ["gtopen", "rules"]  # gtopen、exploit、rules
    hud = sys.argv[6] if len(sys.argv) > 6 else None
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    # 求解器的几场排在前面，让它们尽早开始
    tasks = [(kind, s, hands, out_dir, hud) for kind in kinds for s in range(sessions)]
    start = time.perf_counter()
    with multiprocessing.Pool(workers) as pool:
        for kind, session, count, seconds in pool.imap_unordered(run, tasks):
            print(f"{kind} 第 {session} 场：{count} 手，{seconds / 60:.1f} 分钟；总计已用 {(time.perf_counter() - start) / 60:.1f} 分钟",
                  flush=True)


if __name__ == "__main__":
    main()
