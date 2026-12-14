"""两人底池：求解器预期拿回 和 实际拿回 之差，带误差范围。用法：python diag_gap_ci.py <记录目录> [抽样重解的结果文件]"""

import json
import math
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from diag_analyze import classify, kind_of  # noqa: E402


def mean_ci(values):
    n = len(values)
    m = sum(values) / n
    var = sum((v - m) ** 2 for v in values) / (n - 1)
    return m, 1.96 * math.sqrt(var / n)


gaps = defaultdict(list)
for path in sorted(Path(sys.argv[1]).glob("exploit_s*.json")):
    data = json.loads(path.read_text(encoding="utf-8"))
    first = {}
    for d in data["decisions"]:
        first.setdefault(d["hand"], d)
    for index, record in enumerate(data["hands"]):
        cls, rival = classify(record["history"])
        d = first.get(index)
        if cls != "两人底池" or d is None or d["street"] != "翻牌" or d["ev"] is None:
            continue
        invested = 100 - d["stack"] - d["bet"]
        gaps[kind_of(rival)].append(record["payoff"] + invested - d["ev"])
for rival, values in sorted(gaps.items()):
    m, ci = mean_ci(values)
    print(f"{rival}: {len(values)} 手，实际 − 预期 = {m:+.2f} ± {ci:.2f} 大盲/手")

if len(sys.argv) > 2:
    rows = [r for r in json.loads(Path(sys.argv[2]).read_text(encoding="utf-8")) if r["same_spot"] and r["new_ev"] is not None]
    m, ci = mean_ci([r["new_ev"] - r["old_ev"] for r in rows])
    print(f"抽样 {len(rows)} 手：收窄后的预期 − 原来的预期 = {m:+.2f} ± {ci:.2f}")
    m, ci = mean_ci([r["new_wall"] - r["old_wall"] for r in rows])
    print(f"翻牌用时变化 = {m:+.1f} ± {ci:.1f} 秒；双方范围的牌数 原来 {rows[0]['old_combos']} 收窄后 {rows[0]['new_combos']}")
    print("平均牌数：原来", [round(sum(r['old_combos'][i] for r in rows) / len(rows)) for i in (0, 1)],
          "收窄后", [round(sum(r['new_combos'][i] for r in rows) / len(rows)) for i in (0, 1)])
