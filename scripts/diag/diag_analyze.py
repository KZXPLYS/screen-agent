"""读 diag_gtopen.py 存下的记录，逐手对比“规则”和“GTOpen 翻牌后”，看差距出在哪里。

用法：python diag_analyze.py <记录目录>
"""

import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

HERO = "测试位"
POSTFLOP = ("翻牌", "转牌", "河牌")


def mean_ci(values):
    n = len(values)
    if n < 2:
        return (values[0] if values else 0.0), float("nan")
    m = sum(values) / n
    var = sum((v - m) ** 2 for v in values) / (n - 1)
    return m, 1.96 * math.sqrt(var / n)


def kind_of(name: str) -> str:
    return name.split("-")[0]


def classify(history):
    """这手牌到翻牌时的情况：(类别, 对手名字)。"""
    pre = [a for a in history if a[0] == "翻牌前"]
    folded = {a[1] for a in pre if a[3] == "fold"}
    if HERO in folded:
        return "测试位翻牌前弃牌", None
    remaining = 6 - len(folded)
    if remaining == 1:
        return "翻牌前别人都弃牌", None
    if remaining > 2:
        return "多人底池（两边都用规则）", None
    names = {a[1] for a in pre} - folded - {HERO}
    rival = next(iter(names)) if names else None
    if rival is None:  # 对手翻牌前没有动作记录（例如大盲没人加注）——从翻牌后的记录里找
        rival = next((a[1] for a in history if a[0] != "翻牌前" and a[1] != HERO), "未知")
    return "两人底池", rival


def outcome(record):
    """这手牌对测试位来说怎么结束的。"""
    history = record["history"]
    post = [a for a in history if a[0] in POSTFLOP]
    hero_fold = next((a for a in post if a[1] == HERO and a[3] == "fold"), None)
    if hero_fold:
        return f"我在{hero_fold[0]}弃牌"
    rival_fold = next((a for a in post if a[1] != HERO and a[3] == "fold"), None)
    if rival_fold:
        return f"对手在{rival_fold[0]}弃牌"
    if record["showdown"]:
        return "摊牌赢" if record["showdown"].get(HERO) else "摊牌输"
    return "其他"


def main() -> None:
    folder = Path(sys.argv[1])
    kind = sys.argv[2] if len(sys.argv) > 2 else "gtopen"  # 要分析哪一种：gtopen 或 exploit
    rules_folder = Path(sys.argv[3]) if len(sys.argv) > 3 else folder  # 规则那边的记录在哪个目录
    hands = []  # (session, index, rules_record, gtopen_record)
    decisions = defaultdict(list)  # (session, hand) -> 求解器的决定
    solves = []
    counters = defaultdict(float)
    for gfile in sorted(folder.glob(f"{kind}_s*.json")):
        g = json.loads(gfile.read_text(encoding="utf-8"))
        rfile = rules_folder / gfile.name.replace(kind, "rules")
        if not rfile.exists():
            continue
        r = json.loads(rfile.read_text(encoding="utf-8"))
        n = min(len(g["hands"]), len(r["hands"]))
        print(f"{gfile.name}: GTOpen {len(g['hands'])} 手，规则 {len(r['hands'])} 手，对比前 {n} 手")
        for i in range(n):
            hands.append((g["session"], i, r["hands"][i], g["hands"][i]))
        for d in g["decisions"]:
            if d["hand"] < n:
                decisions[(g["session"], d["hand"])].append(d)
        solves += [s for s in g["solves"] if s["hand"] < n]
        for key, value in g["counters"].items():
            counters[key] += value

    total = len(hands)
    diffs = [b["payoff"] - a["payoff"] for _, _, a, b in hands]
    m, ci = mean_ci(diffs)
    ma, cia = mean_ci([a["payoff"] for _, _, a, _ in hands])
    mb, cib = mean_ci([b["payoff"] for _, _, _, b in hands])
    print(f"\n一共 {total} 手。规则 {ma * 100:+.1f} ± {cia * 100:.1f}，GTOpen {mb * 100:+.1f} ± {cib * 100:.1f}，"
          f"GTOpen 比规则 {m * 100:+.1f} ± {ci * 100:.1f}（每百手，大盲）")
    print("计数：" + "，".join(f"{k} {v:.0f}" for k, v in counters.items()))
    same_pre = sum([x for x in a["history"] if x[0] == "翻牌前"] == [x for x in b["history"] if x[0] == "翻牌前"]
                   for _, _, a, b in hands)
    print(f"两边翻牌前的动作完全相同的手数：{same_pre} / {total}")
    illegal = sum(b["illegal"] for _, _, _, b in hands)
    print(f"GTOpen 这边不合规动作：{illegal}")

    # ---------- 1. 按类别 ----------
    groups = defaultdict(list)
    for (session, index, a, b), diff in zip(hands, diffs):
        cls, rival = classify(b["history"])
        label = cls if rival is None else f"两人底池，对手是{kind_of(rival)}"
        groups[label].append((session, index, a, b, diff))
    print("\n=== 1. 差距来自哪类牌（“贡献”加起来等于总差距）===")
    print(f"{'类别':<22}{'手数':>6}{'规则合计':>10}{'GTOpen合计':>11}{'差':>9}{'每手差':>8}{'对每百手的贡献':>10}")
    for label, rows in sorted(groups.items(), key=lambda kv: sum(r[4] for r in kv[1])):
        sa = sum(r[2]["payoff"] for r in rows)
        sb = sum(r[3]["payoff"] for r in rows)
        d = sb - sa
        print(f"{label:<22}{len(rows):>6}{sa:>12.0f}{sb:>12.0f}{d:>10.0f}{d / len(rows):>10.2f}{d / total * 100:>12.1f}")

    # ---------- 2. 两人底池，按对手类型，带误差范围 ----------
    print("\n=== 2. 两人底池：按对手类型，GTOpen 比规则每手多赢多少（± 95% 误差范围）===")
    for label, rows in sorted(groups.items()):
        if not label.startswith("两人底池"):
            continue
        d, c = mean_ci([r[4] for r in rows])
        used = sum((r[0], r[1]) in decisions for r in rows)
        print(f"{label:<20} {len(rows):>5} 手（其中 {used} 手求解器做过决定）  每手 {d:+.2f} ± {c:.2f} 大盲")

    # ---------- 3. 怎么结束的 ----------
    print("\n=== 3. 两人底池：每种结局的手数和输赢合计（大盲）===")
    for label, rows in sorted(groups.items()):
        if not label.startswith("两人底池"):
            continue
        print(f"-- {label}（{len(rows)} 手）")
        table = defaultdict(lambda: [0, 0.0, 0, 0.0])
        for _, _, a, b, _ in rows:
            oa, ob = outcome(a), outcome(b)
            table[oa][0] += 1
            table[oa][1] += a["payoff"]
            table[ob][2] += 1
            table[ob][3] += b["payoff"]
        print(f"   {'结局':<12}{'规则 手数':>8}{'规则 合计':>10}{'GTOpen 手数':>11}{'GTOpen 合计':>11}")
        for key in sorted(table):
            na, sa, nb, sb = table[key]
            print(f"   {key:<12}{na:>10}{sa:>12.0f}{nb:>12}{sb:>13.0f}")

    # ---------- 4. 求解器预期 vs 实际 ----------
    print("\n=== 4. 求解器预期能从底池拿回多少 vs 实际拿回多少（两人底池，翻牌第一次决定时；单位大盲/手）===")
    print("（“拿回”= 这手牌的输赢 + 翻牌前已经投入的。求解器的预期假设对手按均衡、按估计的范围打）")
    by_rival = defaultdict(list)
    for label, rows in groups.items():
        if not label.startswith("两人底池"):
            continue
        for session, index, a, b, _ in rows:
            ds = decisions.get((session, index))
            if not ds or ds[0]["street"] != "翻牌" or ds[0]["ev"] is None:
                continue
            first = ds[0]
            invested = 100 - first["stack"] - first["bet"]
            by_rival[label].append((first["ev"], b["payoff"] + invested, a["payoff"] + invested, first["pot"], first["reach"]))
    print(f"{'对手':<20}{'手数':>6}{'平均底池':>9}{'求解器预期':>10}{'GTOpen实际':>11}{'规则实际':>9}")
    for label, rows in sorted(by_rival.items()):
        n = len(rows)
        low_reach = sum(r[4] < 1e-3 for r in rows)
        print(f"{label:<20}{n:>6}{sum(r[3] for r in rows) / n:>11.2f}{sum(r[0] for r in rows) / n:>12.2f}"
              f"{sum(r[1] for r in rows) / n:>12.2f}{sum(r[2] for r in rows) / n:>11.2f}"
              f"   （我的牌几乎不在估计范围里的：{low_reach} 手）")

    # ---------- 5. 我下注时对手怎么应对；对手下注时我怎么应对 ----------
    print("\n=== 5. GTOpen 这边：我下注（没人下注时）后，对手的反应，按我当时的胜率分 ===")
    bets = defaultdict(lambda: defaultdict(int))
    faces = defaultdict(lambda: defaultdict(int))
    call_results = defaultdict(list)
    for session, index, a, b in hands:
        ds = decisions.get((session, index))
        if not ds:
            continue
        post = [x for x in b["history"] if x[0] in POSTFLOP]
        hero_actions = [i for i, x in enumerate(post) if x[1] == HERO]
        if len(hero_actions) != len(ds):
            continue  # 这手牌里有的决定不是求解器做的，对应不上
        for d, i in zip(ds, hero_actions):
            rival = kind_of(d["rival"])
            if d["to_call"] == 0 and d["move"] == "raise":
                bucket = "胜率<35%" if d["eq"] < 0.35 else ("胜率35-55%" if d["eq"] < 0.55 else "胜率>55%")
                reply = next((x[3] for x in post[i + 1:] if x[1] != HERO and x[0] == post[i][0]), "无")
                bets[(rival, d["street"], bucket)][reply] += 1
            elif d["to_call"] > 0:
                faces[(rival, d["street"])][d["move"]] += 1
                if d["move"] == "call" and d["street"] == "河牌":
                    call_results[rival].append((b["showdown"].get(HERO, False), b["payoff"]))
    for key in sorted(bets):
        c = bets[key]
        n = sum(c.values())
        print(f"  对{key[0]:<6}{key[1]} {key[2]:<10} 下注 {n:>4} 次：对手弃牌 {c['fold'] / n:>4.0%}，跟注 {c['call'] / n:>4.0%}，加注 {c['raise'] / n:>4.0%}")
    print("\n=== 6. GTOpen 这边：面对对手下注时我的选择 ===")
    for key in sorted(faces):
        c = faces[key]
        n = sum(c.values())
        print(f"  对{key[0]:<6}{key[1]} 面对下注 {n:>4} 次：弃牌 {c['fold'] / n:>4.0%}，跟注 {c['call'] / n:>4.0%}，加注 {c['raise'] / n:>4.0%}")
    for rival, rows in sorted(call_results.items()):
        print(f"  河牌跟注{rival}的下注 {len(rows)} 次，摊牌赢了 {sum(w for w, _ in rows)} 次")

    # 规则这边面对下注时的选择（从动作记录里数）
    print("\n=== 7. 规则这边：两人底池里面对对手下注时的选择（对照）===")
    rule_faces = defaultdict(lambda: defaultdict(int))
    rule_bets = defaultdict(lambda: defaultdict(int))
    for label, rows in groups.items():
        if not label.startswith("两人底池"):
            continue
        rival = label.replace("两人底池，对手是", "")
        for _, _, a, b, _ in rows:
            for which, record, store_f, store_b in (("规则", a, rule_faces, rule_bets),):
                level = {}
                street = None
                for x in record["history"]:
                    if x[0] not in POSTFLOP:
                        continue
                    if x[0] != street:
                        street, level = x[0], {}
                    top = max(level.values(), default=0.0)
                    if x[1] == HERO:
                        if top > level.get(HERO, 0.0):
                            store_f[(rival, street)][x[3]] += 1
                        else:
                            store_b[(rival, street)]["bet" if x[3] == "raise" else "check"] += 1
                    if x[3] in ("raise", "call"):
                        level[x[1]] = x[4]
    for key in sorted(rule_faces):
        c = rule_faces[key]
        n = sum(c.values())
        print(f"  对{key[0]:<6}{key[1]} 面对下注 {n:>4} 次：弃牌 {c['fold'] / n:>4.0%}，跟注 {c['call'] / n:>4.0%}，加注 {c['raise'] / n:>4.0%}")
    print("  规则这边没人下注时：")
    for key in sorted(rule_bets):
        c = rule_bets[key]
        n = sum(c.values())
        print(f"  对{key[0]:<6}{key[1]} 轮到我 {n:>4} 次：下注 {c['bet'] / n:>4.0%}")
    print("  GTOpen 这边没人下注时：")
    g_open = defaultdict(lambda: defaultdict(int))
    for ds in decisions.values():
        for d in ds:
            if d["to_call"] == 0:
                g_open[(kind_of(d["rival"]), d["street"])]["bet" if d["move"] == "raise" else "check"] += 1
    for key in sorted(g_open):
        c = g_open[key]
        n = sum(c.values())
        print(f"  对{key[0]:<6}{key[1]} 轮到我 {n:>4} 次：下注 {c['bet'] / n:>4.0%}")

    # ---------- 8. 用时 ----------
    print("\n=== 8. 每次求解的用时（秒）：纯求解 / 含建树和读结果 ===")
    for street in POSTFLOP:
        rows = [s for s in solves if s["street"] == street]
        if not rows:
            continue
        pure = sorted(s["solve"] for s in rows)
        wall = sorted(s["wall"] for s in rows)

        def q(values, p):
            return values[min(len(values) - 1, int(p * len(values)))]

        print(f"  {street}：{len(rows):>4} 次  纯求解 中位 {statistics.median(pure):.1f} / 九成以内 {q(pure, 0.9):.1f} / 最长 {pure[-1]:.1f}"
              f"   含建树 中位 {statistics.median(wall):.1f} / 九成以内 {q(wall, 0.9):.1f} / 最长 {wall[-1]:.1f}")
    by_rival_time = defaultdict(list)
    for s in solves:
        if s["street"] == "翻牌":
            by_rival_time[kind_of(s["rival"])].append(s["wall"])
    for rival, values in sorted(by_rival_time.items()):
        print(f"  翻牌，对手是{rival}：{len(values)} 次，含建树中位 {statistics.median(values):.1f} 秒")


if __name__ == "__main__":
    main()
