"""生成翻牌前的打法表：让 GTOpen 把翻牌前提前解好，存成文件，对战时只查表。

要用显卡，一共十分钟左右（整桌均衡那一次最慢）。需要先在 WSL 里装好 GTOpen，见 README。

运行方式（先 conda activate screen-agent）：
    python scripts/make_preflop_tables.py                          用 data/hud/sim_table.json 里的对手统计
    python scripts/make_preflop_tables.py --hud 文件 --out 目录
    python scripts/make_preflop_tables.py --stacks 100 35 230 140 100 55 --out data/preflop/stacks_exact
                                                                   每个人的筹码不同时，按实际筹码解
    python scripts/make_preflop_tables.py --stacks 100 35 230 140 100 55 --buckets 30 60 100 --out data/preflop/stacks_bucket
                                                                   先把对手的筹码归到 30、60、100 三档再解

对手的顺序按统计文件里的顺序：第一个是我的下家，然后顺时针。这和 scripts/sim_match.py 里的座位一致。
"""

import argparse
import json
from pathlib import Path

from screen_agent.paths import DATA_DIR
from screen_agent.tasks.poker.preflop_table import bucket, build_tables
from screen_agent.tasks.poker.stats import StatsTracker


def main() -> None:
    parser = argparse.ArgumentParser(description="生成翻牌前的打法表")
    parser.add_argument("--hud", default=str(DATA_DIR / "hud" / "sim_table.json"),
                        help="对手的统计文件（用 scripts/make_hud.py 生成）")
    parser.add_argument("--out", default=str(DATA_DIR / "preflop" / "sim_table"), help="表存到哪个目录")
    parser.add_argument("--stacks", nargs=6, type=float, metavar="大盲数",
                        help="每个人的筹码：先是我，然后是 5 个对手（按统计文件里的顺序）；不给就都是 100")
    parser.add_argument("--buckets", nargs="+", type=float, metavar="大盲数",
                        help="把对手的筹码归到这几档里最近的一档再解（比我多的部分先按我的筹码封顶）；不给就按实际筹码解")
    args = parser.parse_args()

    saved = json.loads(Path(args.hud).read_text(encoding="utf-8"))
    players = list(saved)
    tracker = StatsTracker()
    tracker.merge(saved)
    stats = {name: tracker.get(name) for name in players}
    for name in players:
        s = stats[name]
        print(f"{name}：{s.hands} 手，VPIP {s.vpip:.1%}，PFR {s.pfr:.1%}，3bet {s.three_bet:.1%}", flush=True)
    stacks, hero_stack = None, 100.0
    if args.stacks:
        hero_stack = args.stacks[0]
        stacks = dict(zip(players, args.stacks[1:]))
        if args.buckets:
            stacks = {name: bucket(stack, hero_stack, args.buckets) for name, stack in stacks.items()}
        print(f"我的筹码 {hero_stack:g}；对手的筹码（解的时候用的）：{stacks}", flush=True)
    build_tables(players, stats, Path(args.out), stacks=stacks, hero_stack=hero_stack,
                 log=lambda text: print(text, flush=True))


if __name__ == "__main__":
    main()
