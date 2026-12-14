"""试解几个河牌局面，检查求解结果是否合理，并估算批量生成数据的速度。

每个局面这样产生：
    1. 选一条两人底池的翻牌前路线（一人加注、一人跟注），双方的范围由翻牌前网络给出
    2. 随机发 5 张公共牌
    3. 假设翻牌和转牌双方都过牌，到河牌时底池和范围不变
    4. 交给求解器，解出双方每手牌在每个决策点的动作频率

第 3 步是试验阶段的简化：真实牌局里翻牌和转牌的下注会改变双方的范围。

运行方式（先 conda activate screen-agent）：
    python scripts/river_pilot.py              解 6 个局面
    python scripts/river_pilot.py -n 12 --seed 1

结果保存在 data/river/pilot-seed<种子>.jsonl，每行一个局面的完整解。
"""

import argparse
import dataclasses
import json
import random
import time

from screen_agent.paths import DATA_DIR
from screen_agent.tasks.poker.learn.river import RiverSolution, single_raised_pot, solve_river
from screen_agent.tasks.poker.learn.strategy import PreflopPolicy

# (加注方, 跟注方)
LINES = [("BTN", "BB"), ("CO", "BB"), ("HJ", "BB"), ("UTG", "BB"), ("SB", "BB"), ("CO", "BTN")]
ACTION_NAMES = {"c": "过牌/跟注", "f": "弃牌"}


def action_name(token: str, pot_chips: float) -> str:
    if token in ACTION_NAMES:
        return ACTION_NAMES[token]
    kind = "下注" if token[0] == "b" else "加注"
    return f"{kind}{int(token[1:]) / 100:g}BB"


def overall(solution: RiverSolution, history: str) -> str:
    """某个决策点上，整个范围平均下来各动作的频率。"""
    node = next(n for n in solution.nodes if n.history == history)
    weights = solution.weights[node.player]
    total = sum(weights)
    parts = []
    for i, token in enumerate(node.actions):
        share = sum(w * row[i] for w, row in zip(weights, node.strategy)) / total
        parts.append(f"{action_name(token, solution.pot_bb * 100)} {share:.0%}")
    return "，".join(parts)


def by_strength(solution: RiverSolution, history: str) -> list[str]:
    """把范围按摊牌胜率分成五档，看每一档在这个决策点怎么打。"""
    node = next(n for n in solution.nodes if n.history == history)
    equity = solution.equity[node.player]
    order = sorted(range(len(equity)), key=lambda i: equity[i])
    lines = []
    for label, lo, hi in (("最弱的五分之一", 0.0, 0.2), ("较弱", 0.2, 0.4), ("中等", 0.4, 0.6),
                          ("较强", 0.6, 0.8), ("最强的五分之一", 0.8, 1.0)):
        group = order[int(lo * len(order)) : int(hi * len(order))]
        if not group:
            continue
        shares = [sum(node.strategy[i][a] for i in group) / len(group) for a in range(len(node.actions))]
        text = "，".join(f"{action_name(t, 0)} {s:.0%}" for t, s in zip(node.actions, shares))
        lines.append(f"      {label:<8} {text}")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description="试解几个河牌局面")
    parser.add_argument("-n", "--count", type=int, default=6, help="解几个局面（默认 6）")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    policy = PreflopPolicy()
    lines = {pair: single_raised_pot(policy, *pair) for pair in LINES}
    rng = random.Random(args.seed)
    deck = [rank + suit for rank in "23456789TJQKA" for suit in "cdhs"]

    out = DATA_DIR / "river" / f"pilot-seed{args.seed}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    total_rows, start = 0, time.perf_counter()

    with out.open("w", encoding="utf-8") as f:
        for index in range(1, args.count + 1):
            line = lines[LINES[(index - 1) % len(LINES)]]
            board = tuple(rng.sample(deck, 5))
            opener_is_oop = line.oop == line.opener
            oop_range, ip_range = (
                (line.opener_range, line.caller_range) if opener_is_oop else (line.caller_range, line.opener_range)
            )
            solution = solve_river(board, line.pot_bb, line.stack_bb, oop_range, ip_range)
            total_rows += solution.rows()

            record = dataclasses.asdict(solution) | {
                "opener": line.opener, "caller": line.caller, "open_to_bb": line.open_to_bb,
                "oop_is_preflop_aggressor": opener_is_oop,
            }
            f.write(json.dumps(record) + "\n")

            oop_name = f"{line.oop}（{'加注方' if opener_is_oop else '跟注方'}）"
            print(f"#{index} {line.opener} 加注到 {line.open_to_bb:g}BB，{line.caller} 跟注；公共牌 {' '.join(board)}")
            print(f"   底池 {solution.pot_bb:g}BB，后手 {solution.stack_bb:g}BB；先行动的是 {oop_name}；"
                  f"范围 {len(solution.hands[0])} 手对 {len(solution.hands[1])} 手")
            print(f"   {solution.iterations} 轮，{solution.seconds:.1f} 秒，误差 {solution.exploitability_pct:.2f}% 底池，"
                  f"{len(solution.nodes)} 个决策点，{solution.rows()} 条数据")
            print(f"   先行动方整体：{overall(solution, 'root')}")
            print("\n".join(by_strength(solution, "root")))
            print(f"   对方过牌后，后行动方整体：{overall(solution, 'c')}")
            print("\n".join(by_strength(solution, "c")))
            print()

    elapsed = time.perf_counter() - start
    print(f"共 {args.count} 个局面，{total_rows} 条数据，用时 {elapsed:.0f} 秒，平均每个局面 {elapsed / args.count:.1f} 秒")
    print(f"结果保存在 {out}")


if __name__ == "__main__":
    main()
