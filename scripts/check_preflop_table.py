"""检查翻牌前的打法表：表里有什么、常见局面怎么打、实际打牌时有多少局面查得到。

不用显卡，不启动求解器。先运行 scripts/make_preflop_tables.py 生成表。

运行方式（先 conda activate screen-agent）：
    python scripts/check_preflop_table.py              看表的内容，并在模拟器里打 600 手统计查得到的比例
    python scripts/check_preflop_table.py --hands 3000
"""

import argparse
import json
from collections import Counter
from pathlib import Path

from screen_agent.paths import DATA_DIR
from screen_agent.tasks.poker.engine import Player, play_hand
from screen_agent.tasks.poker.preflop_table import CLASS_NAMES, PreflopBook, Table
from screen_agent.tasks.poker.preflop_table_strategy import TABLES, TablePreflop, TablePreflopEquilibrium
from screen_agent.tasks.poker.spot import Move, Spot
from screen_agent.tasks.poker.stats import StatsTracker
from screen_agent.tasks.poker.strategies import Baseline, CallingStation, Maniac

SHOW = ["AA", "TT", "55", "AKs", "A5s", "KQo", "ATo", "T9s", "K9o", "76s", "Q8o", "72o"]
# 我坐庄位时的几个常见局面：每一步是那个决策点上的动作种类
LINES = {
    "前面都弃牌": ["fold", "fold", "fold"],
    "UTG 平跟，其余弃牌": ["call", "fold", "fold"],
    "HJ 加注，CO 弃牌": ["fold", "raise", "fold"],
    "我加注，SB 再加注，BB 弃牌": ["fold", "fold", "fold", "raise", "raise", "fold"],
}


def walk(table: Table, kinds: list[str]) -> tuple[int, ...] | None:
    path: tuple[int, ...] = ()
    for kind in kinds:
        node = table.nodes.get(path)
        choices = [i for i, (k, _) in enumerate(node.actions) if k == kind] if node else []
        if not choices:
            return None
        path += (choices[0],)
    return path


def show_tables(book: PreflopBook) -> None:
    print(f"均衡表（我坐庄位时用的）：{len(book.equilibrium('BTN').nodes)} 个决策点")
    for position, table in book.exploit.items():
        solve = table.meta["solve"]
        print(f"针对表（我坐 {position}）：{len(table.nodes)} 个决策点，求解 {solve['seconds']:.0f} 秒")
    button = book.exploit.get("BTN")
    if button is None:
        return
    print("\n我坐庄位时，每个位置上是谁、给的统计、模型实际对应的统计：")
    for position, name in button.meta["seating"].items():
        print(f"  {position:3s} {name}：给的 {button.meta['stats'][name]}")
        print(f"      模型 {button.meta['implied'][position]}")

    for title, kinds in LINES.items():
        print(f"\n【{title}】轮到我（庄位）")
        for label, table in (("均衡", book.equilibrium("BTN")), ("针对", button)):
            path = walk(table, kinds)
            node = table.nodes.get(path) if path is not None else None
            if node is None or node.strategy is None:
                print(f"  {label}：表里没有这个局面")
                continue
            print(f"  {label}：" + "；".join(
                f"{name} " + "/".join(f"{100 * node.strategy[i, CLASS_NAMES.index(name)]:.0f}" for i in range(len(node.actions)))
                for name in SHOW))
            print("        （每手牌后面的数字依次是：" + "、".join(f"{kind} {to:g}" for kind, to in node.actions) + "，单位 %）")


class Probe(TablePreflop):
    """只用来统计查表的情况：翻牌后按基线的规则打，不启动求解器。"""

    def __init__(self, tables: Path) -> None:
        self.missed: Counter = Counter()
        super().__init__(tables=tables)

    def _postflop(self, spot: Spot) -> Move:
        return Baseline._postflop(self, spot)

    def _preflop(self, spot: Spot) -> Move:
        before = self.table_misses
        move = super()._preflop(spot)
        if self.table_misses > before:
            line = " ".join(f"{a.position}:{a.kind if a.kind != 'raise' else f'加到{a.to_bb:g}'}"
                            for a in spot.history if a.kind != "fold")
            self.missed[f"我在 {spot.position}｜{line or '前面都弃牌'}"] += 1
        return move


class ProbeEquilibrium(Probe):
    MIX = TablePreflopEquilibrium.MIX


def simulate(hands: int, hud: Path, tables: Path, stacks: list[float] | None) -> None:
    for strategy in (Probe(tables), ProbeEquilibrium(tables)):
        players = [Player("测试位", strategy), Player("爱3bet-1", Maniac()), Player("基线-1", Baseline()),
                   Player("跟注站", CallingStation()), Player("爱3bet-2", Maniac()), Player("基线-2", Baseline())]
        stats = StatsTracker()
        stats.merge(json.loads(hud.read_text(encoding="utf-8")), skip=("测试位",))
        total = 0.0
        for hand in range(hands):
            total += play_hand(players, button=hand % len(players), seed=7_000_000 + hand, stats=stats,
                               stacks_bb=stacks).payoffs_bb[0]
        decisions, misses = strategy.table_decisions, strategy.table_misses
        label = "完全针对" if strategy.MIX == 1 else "完全均衡"
        print(f"\n{label}，{hands} 手：翻牌前查表决定 {decisions} 次，查不到 {misses} 次"
              f"（{misses / max(1, decisions + misses):.1%}）；我的统计 VPIP {stats.get('测试位').vpip:.0%}、"
              f"PFR {stats.get('测试位').pfr:.0%}、3bet {stats.get('测试位').three_bet:.0%}")
        for line, count in strategy.missed.most_common(8):
            print(f"   查不到 {count} 次：{line}")
        strategy.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="检查翻牌前的打法表")
    parser.add_argument("--hands", type=int, default=600, help="在模拟器里打多少手（默认 600，0 表示不打）")
    parser.add_argument("--hud", default=str(DATA_DIR / "hud" / "sim_table.json"), help="对手的统计文件")
    parser.add_argument("--tables", default=str(TABLES), help="打法表所在的目录")
    parser.add_argument("--stacks", nargs=6, type=float, metavar="大盲数",
                        help="每个人每手牌开始时的筹码：先是测试位，然后是 5 个对手；不给就都是 100")
    args = parser.parse_args()
    tables = Path(args.tables)
    show_tables(PreflopBook(tables))
    if args.hands:
        simulate(args.hands, Path(args.hud), tables, args.stacks)


if __name__ == "__main__":
    main()
