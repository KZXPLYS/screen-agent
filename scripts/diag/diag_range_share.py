"""跟注站的范围估计得有多宽：估计出的范围里，有多少落在他实际上根本不会玩的牌上。

跟注站翻牌前的真实打法：需要跟注时，只玩排名前 60% 的牌（且要跟的不超过 10 大盲）；大盲位没人加注时任何牌都过牌。

用法：python diag_range_share.py <看对手的记录目录>
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from diag_analyze import classify  # noqa: E402
from screen_agent.tasks.poker.gtopen_strategy import GTOpenPostflop  # noqa: E402
from screen_agent.tasks.poker.handrank import hand_percentile  # noqa: E402
from screen_agent.tasks.poker.learn.ranges import _CLASSES  # noqa: E402
from screen_agent.tasks.poker.spot import Action  # noqa: E402

strategy = GTOpenPostflop()
estimator = strategy._ranges


def cards_of(example):
    return (example[:2], example[2:]) if isinstance(example, str) else tuple(example)


COUNT = [6 if name[0] == name[1] else (4 if name.endswith("s") else 12) for name, _ in _CLASSES]
PCT = [hand_percentile(*cards_of(example)) for _, example in _CLASSES]
print("例子：", _CLASSES[0], PCT[0], _CLASSES[-1], PCT[-1])

rows = defaultdict(list)
lines = defaultdict(int)
for path in sorted(Path(sys.argv[1]).glob("exploit_s*.json")):
    data = json.loads(path.read_text(encoding="utf-8"))
    for record in data["hands"]:
        cls, rival = classify(record["history"])
        if cls != "两人底池" or not rival.startswith("跟注站"):
            continue
        pre = [Action(*a) for a in record["history"] if a[0] == "翻牌前"]
        his = [a for a in pre if a.name == rival]
        position = his[0].position
        called = any(a.kind == "call" for a in his)
        weights = estimator.preflop_weights(tuple(pre), position, 0.6)
        mass = [w * c for w, c in zip(weights, COUNT)]
        total = sum(mass)
        outside = sum(m for m, p in zip(mass, PCT) if p > 0.60) / total
        # 另一种估计：放宽只放宽到他会入池的那部分牌（前 66%，即他的 VPIP），其余的牌用普通的最低值
        narrow = estimator.preflop_weights(tuple(pre), position, 0.05)
        fixed = [max(n, 0.6 if p <= 0.66 else 0.05) if True else n for n, p in zip(narrow, PCT)]
        # 注意：preflop_weights 对每个动作分别取 max 再相乘；这里只有一个自愿动作时两者相同
        fmass = [w * c for w, c in zip(fixed, COUNT)]
        foutside = sum(m for m, p in zip(fmass, PCT) if p > 0.60) / sum(fmass)
        key = "跟注入池" if called else "大盲过牌（没人加注）"
        rows[key].append((outside, foutside, len(his)))
        lines[(key, "/".join(f"{a.position}:{a.kind}" for a in pre if a.kind != "fold"))] += 1

for key, values in rows.items():
    n = len(values)
    print(f"\n{key}：{n} 手")
    print(f"  现在的估计：范围里排名在后 40% 的牌占 {sum(v[0] for v in values) / n:.1%}")
    print(f"  换一种估计（只放宽到前 66%）：占 {sum(v[1] for v in values) / n:.1%}")
    print(f"  他在翻牌前的动作次数：平均 {sum(v[2] for v in values) / n:.2f}")
print("\n最常见的翻牌前过程：")
for (key, line), n in sorted(lines.items(), key=lambda kv: -kv[1])[:8]:
    print(f"  {n:>4}  {key}  {line}")
