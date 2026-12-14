"""单独重打某一场的某一手牌（开局载入 HUD），用来复现问题。

用法：python repro_hand.py <场> <手> [exploit|gtopen]
"""

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, r"D:\Projects\Claude\scripts")
sys.path.insert(0, str(Path(__file__).parent))

import sim_match  # noqa: E402
from diag_gtopen import Logged, LoggedExploit  # noqa: E402
from screen_agent.tasks.poker.engine import Player, play_hand  # noqa: E402
from screen_agent.tasks.poker.stats import StatsTracker  # noqa: E402

session, hand = int(sys.argv[1]), int(sys.argv[2])
kind = sys.argv[3] if len(sys.argv) > 3 else "exploit"
strategy = (LoggedExploit if kind == "exploit" else Logged)()
strategy.hand_index = hand
players = [Player("测试位", strategy)] + sim_match.opponents()
stats = StatsTracker()
stats.merge(json.loads(Path(r"D:\Projects\Claude\data\hud\sim_table.json").read_text(encoding="utf-8")), skip=("测试位",))
start = time.perf_counter()
try:
    result = play_hand(players, button=hand % len(players), seed=session * 100_003 + hand, stats=stats)
    print("输赢", result.payoffs_bb[0], "用时", round(time.perf_counter() - start, 1))
    for a in result.history:
        print("  ", a.street, a.name, a.position, a.kind, a.to_bb)
finally:
    print("端口", strategy._port, "服务还在运行:", strategy._solver.alive() if strategy._solver else None)
    for s in strategy.solve_log:
        print("求解", s["street"], s["rival"], "纯求解", round(s["solve"], 1), "全程", round(s["wall"], 1), "用了统计", s["profiled"])
    for d in strategy.decisions:
        print("决定", d["street"], d["cards"], d["board"], d["labels"], [round(x, 2) for x in d["strategy"]], d["move"], d["to"])
    print(strategy.counters())
    strategy.close()
