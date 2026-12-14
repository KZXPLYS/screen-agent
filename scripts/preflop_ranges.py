"""查看训练好的翻牌前网络学到了什么范围，用来人工检查它合不合理。

运行方式（先 conda activate screen-agent）：
    python scripts/preflop_ranges.py              各位置没人加注时的开池比例，以及 BTN 位的范围图
    python scripts/preflop_ranges.py --position UTG
    python scripts/preflop_ranges.py --position BB --line "BTN/2.5bb/SB/fold"   大盲面对 BTN 加注

范围图的读法：行和列都是点数，对角线是对子，右上角是同花，左下角是不同花。
R 加注，C 跟注，K 过牌，点表示弃牌。
"""

import argparse

from screen_agent.tasks.poker.learn.pokerbench import ORDER, preflop_spot
from screen_agent.tasks.poker.learn.strategy import PreflopPolicy

RANKS = "AKQJT98765432"
SYMBOL = {"raise": "R", "call": "C", "check": "K", "fold": "."}


def holding(row: int, column: int) -> tuple[str, int]:
    """范围图上一个格子对应的一手具体的牌，以及这种牌有多少种花色组合。"""
    high, low = RANKS[min(row, column)], RANKS[max(row, column)]
    if row == column:
        return f"{high}s{low}h", 6
    if column > row:
        return f"{high}s{low}s", 4  # 右上角：同花
    return f"{high}s{low}h", 12  # 左下角：不同花


def decisions(policy: PreflopPolicy, line: str, position: str) -> dict[tuple[int, int], str]:
    result = {}
    for row in range(13):
        for column in range(13):
            probabilities, _ = policy.evaluate(preflop_spot(line, position, holding(row, column)[0]))
            result[(row, column)] = max(probabilities, key=probabilities.get)
    return result


def share(grid: dict[tuple[int, int], str], kind: str) -> float:
    """按花色组合数加权，kind 这类动作占所有起手牌的比例。"""
    total = sum(holding(r, c)[1] for r, c in grid)
    return sum(holding(r, c)[1] for (r, c), k in grid.items() if k == kind) / total


def main() -> None:
    parser = argparse.ArgumentParser(description="查看翻牌前网络学到的范围")
    parser.add_argument("--position", default="BTN", choices=ORDER)
    parser.add_argument("--line", default="", help='我之前的行动序列，例如 "BTN/2.5bb/SB/fold"；不写表示没人加注')
    args = parser.parse_args()

    policy = PreflopPolicy()

    print("--- 没人加注时，各位置用多大比例的牌开池加注 ---")
    for position in ORDER[:-1]:  # 大盲位没有“开池”
        print(f"{position:<4} {share(decisions(policy, '', position), 'raise'):5.1%}")

    grid = decisions(policy, args.line, args.position)
    spot = preflop_spot(args.line, args.position, "AsAh")
    print(f"\n--- {args.position} 位的范围图，之前的行动：{args.line or '没人加注'} ---")
    print("    " + " ".join(RANKS))
    for row in range(13):
        print(f"  {RANKS[row]} " + " ".join(SYMBOL[grid[(row, column)]] for column in range(13)))
    print("  ".join(f"{name} {share(grid, kind):.1%}" for kind, name in
                    (("raise", "加注"), ("call", "跟注"), ("check", "过牌"), ("fold", "弃牌"))
                    if share(grid, kind) > 0))
    _, raise_to = policy.evaluate(spot)
    if spot.min_raise_to_bb is not None:
        print(f"加注时加到 {raise_to:g} 个大盲")


if __name__ == "__main__":
    main()
