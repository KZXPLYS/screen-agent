"""验证：跟注站的范围估计得太宽，是不是“求解器预期”比“实际拿回”高出一截的原因。

从 6000 手里抽一部分“两人底池、对手是跟注站”的牌，用收窄后的范围估计（只放宽到他入池率那么多的牌）
重新打一遍，比较翻牌第一次决定时求解器预期能拿回多少。

用法：python diag_range_resolve.py <看对手的记录目录> <每隔几手抽一手> <输出文件>
"""

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, r"D:\Projects\Claude\scripts")
sys.path.insert(0, str(Path(__file__).parent))

import sim_match  # noqa: E402
from diag_analyze import classify  # noqa: E402
from diag_gtopen import LoggedExploit  # noqa: E402
from screen_agent.tasks.poker.engine import Player, play_hand  # noqa: E402
from screen_agent.tasks.poker.stats import StatsTracker  # noqa: E402

HUD = r"D:\Projects\Claude\data\hud\sim_table.json"


class Narrow(LoggedExploit):
    vpip_ranges = True


def main() -> None:
    folder, step, out = Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3])
    picked = []
    for path in sorted(folder.glob("exploit_s*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        first = {}
        for d in data["decisions"]:
            first.setdefault(d["hand"], d)
        flop_solve = {s["hand"]: s for s in data["solves"] if s["street"] == "翻牌"}
        for index, record in enumerate(data["hands"]):
            cls, rival = classify(record["history"])
            d = first.get(index)
            if cls != "两人底池" or not rival.startswith("跟注站") or d is None or d["street"] != "翻牌" or d["ev"] is None:
                continue
            picked.append((data["session"], index, record, d, flop_solve.get(index)))
    picked = picked[::step]
    print(f"抽出 {len(picked)} 手", flush=True)

    strategy = Narrow()
    players = [Player("测试位", strategy)] + sim_match.opponents()
    stats = StatsTracker()
    stats.merge(json.loads(Path(HUD).read_text(encoding="utf-8")), skip=("测试位",))
    rows = []
    try:
        for session, index, record, old, old_solve in picked:
            strategy.hand_index = len(rows)
            before_d, before_s = len(strategy.decisions), len(strategy.solve_log)
            start = time.perf_counter()
            result = play_hand(players, button=index % len(players), seed=session * 100_003 + index, stats=stats)
            new = next((d for d in strategy.decisions[before_d:] if d["street"] == "翻牌"), None)
            solve = next((s for s in strategy.solve_log[before_s:] if s["street"] == "翻牌"), None)
            invested = 100 - old["stack"] - old["bet"]
            row = {
                "session": session, "hand": index, "cards": old["cards"], "board": old["board"],
                "old_ev": old["ev"], "old_eq": old["eq"], "old_back": record["payoff"] + invested,
                "old_combos": old_solve["combos"] if old_solve else None, "old_wall": old_solve["wall"] if old_solve else None,
                "new_ev": new["ev"] if new else None, "new_eq": new["eq"] if new else None,
                "new_back": result.payoffs_bb[0] + invested,
                "new_combos": solve["combos"] if solve else None, "new_wall": solve["wall"] if solve else None,
                "same_spot": bool(new) and new["cards"] == old["cards"] and new["board"] == old["board"]
                and abs(new["pot"] - old["pot"]) < 1e-6,
            }
            rows.append(row)
            print(f"{len(rows):>3} 场{session} 手{index} {''.join(old['cards'])} {''.join(old['board'])} "
                  f"预期 {old['ev']:.2f} -> {row['new_ev'] if row['new_ev'] is None else round(row['new_ev'], 2)}  "
                  f"胜率 {old['eq']:.2f} -> {row['new_eq'] if row['new_eq'] is None else round(row['new_eq'], 2)}  "
                  f"翻牌用时 {row['old_wall'] or 0:.1f} -> {row['new_wall'] or 0:.1f}  ({time.perf_counter() - start:.0f}s)",
                  flush=True)
            out.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    finally:
        print(strategy.counters(), flush=True)
        strategy.close()

    ok = [r for r in rows if r["same_spot"] and r["new_ev"] is not None]
    n = len(ok)
    if n:
        avg = lambda key: sum(r[key] for r in ok) / n  # noqa: E731
        print(f"\n可比较的 {n} 手（单位：大盲/手）")
        print(f"  求解器预期拿回：原来 {avg('old_ev'):.2f} -> 收窄后 {avg('new_ev'):.2f}")
        print(f"  我这手牌的胜率：原来 {avg('old_eq'):.3f} -> 收窄后 {avg('new_eq'):.3f}")
        print(f"  实际拿回：原来 {avg('old_back'):.2f}，收窄后重打 {avg('new_back'):.2f}（手数少，仅供参考）")
        print(f"  翻牌求解用时（含建树）：原来 {avg('old_wall'):.1f} 秒 -> 收窄后 {avg('new_wall'):.1f} 秒")


if __name__ == "__main__":
    main()
