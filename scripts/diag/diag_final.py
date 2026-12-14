"""三种打法在同样 6000 手牌上的逐手对比：规则、GTOpen 均衡、GTOpen 看对手。

用法：python diag_final.py <均衡和规则的记录目录> <看对手的记录目录>
"""

import json
import math
import sys
from pathlib import Path


def mean_ci(values):
    n = len(values)
    m = sum(values) / n
    var = sum((v - m) ** 2 for v in values) / (n - 1)
    return m * 100, 1.96 * math.sqrt(var / n) * 100


def load(folder, kind):
    out = []
    for s in range(3):
        data = json.loads((Path(folder) / f"{kind}_s{s}.json").read_text(encoding="utf-8"))
        out.append([h["payoff"] for h in data["hands"]])
    return out


base, exploit_dir = sys.argv[1], sys.argv[2]
rules, gto, exploit = load(base, "rules"), load(base, "gtopen"), load(exploit_dir, "exploit")
print("每场手数：", [len(x) for x in rules], [len(x) for x in gto], [len(x) for x in exploit])


def flat(x):
    return [v for s in x for v in s]


def show(label, values):
    m, ci = mean_ci(values)
    print(f"{label:<24} {m:+7.1f} ± {ci:.1f}")


print("\n== 全部 6000 手（每百手，大盲）==")
show("规则", flat(rules))
show("GTOpen 均衡", flat(gto))
show("GTOpen 看对手", flat(exploit))
show("看对手 − 规则", [a - b for a, b in zip(flat(exploit), flat(rules))])
show("看对手 − 均衡", [a - b for a, b in zip(flat(exploit), flat(gto))])
show("均衡 − 规则", [a - b for a, b in zip(flat(gto), flat(rules))])

print("\n== 分场 ==")
for s in range(3):
    print(f"第 {s} 场")
    show("  看对手 − 规则", [a - b for a, b in zip(exploit[s], rules[s])])
    show("  看对手 − 均衡", [a - b for a, b in zip(exploit[s], gto[s])])
