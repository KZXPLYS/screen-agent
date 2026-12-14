"""生成模拟器牌桌上各个对手的“完整 HUD”，存成文件。

实际打牌时通常一坐下就能看到对手的 HUD，不用自己从第一手牌开始慢慢攒。
这个脚本做的就是那件事：让对手们先打很多手牌，把累计出来的统计存下来；
之后 sim_match.py 用 --hud 载入它，测试位从第一手牌起就知道每个对手的习惯。

用的牌和 sim_match.py 默认的牌不重复（种子不同）。不调用任何大模型，不用显卡。

运行方式（先 conda activate screen-agent）：
    python scripts/make_hud.py                               12 场、每场 2000 手、6 个进程
    python scripts/make_hud.py --sessions 4 --workers 4      少打一些
"""

import argparse
import json
import multiprocessing
import time
from pathlib import Path

from screen_agent.paths import DATA_DIR
from screen_agent.tasks.poker.engine import Player, play_hand
from screen_agent.tasks.poker.stats import StatsTracker
from sim_match import learned_preflop, opponents, percent

HERO = "测试位"


def run_session(task: tuple[int, int, int, list[float] | None]) -> dict:
    session, hands, seed, stacks = task
    try:
        import torch

        torch.set_num_threads(1)
    except ImportError:
        pass
    players = [Player(HERO, learned_preflop())] + opponents()
    stats = StatsTracker()
    for hand in range(hands):
        play_hand(players, button=hand % len(players), seed=seed * 1_000_003 + session * 100_003 + hand, stats=stats,
                  stacks_bb=stacks)
    return stats.to_dict()


def main() -> None:
    parser = argparse.ArgumentParser(description="生成模拟器对手的完整 HUD")
    parser.add_argument("--hands", type=int, default=2000, help="每场打多少手（默认 2000）")
    parser.add_argument("--sessions", type=int, default=12, help="打多少场（默认 12）")
    parser.add_argument("--workers", type=int, default=6, help="同时运行的进程数（默认 6）")
    parser.add_argument("--seed", type=int, default=9, help="随机种子（默认 9，和对战默认用的 0 不同）")
    parser.add_argument("--out", default=str(DATA_DIR / "hud" / "sim_table.json"), help="存到哪里")
    parser.add_argument("--stacks", nargs=6, type=float, metavar="大盲数",
                        help="每个人每手牌开始时的筹码：先是测试位，然后是 5 个对手；不给就都是 100")
    args = parser.parse_args()

    tasks = [(session, args.hands, args.seed, args.stacks) for session in range(args.sessions)]
    start = time.perf_counter()
    total = StatsTracker()
    with multiprocessing.Pool(args.workers) as pool:
        for done, counts in enumerate(pool.imap_unordered(run_session, tasks), start=1):
            total.merge(counts, skip=(HERO,))  # 测试位自己的统计不存
            print(f"   {done}/{len(tasks)} 场  已用 {(time.perf_counter() - start) / 60:.1f} 分钟", flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(total.to_dict(), ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"已保存到 {out}（每个对手 {args.hands * args.sessions} 手）")

    print("\n玩家        VPIP    PFR   3bet | 有主动权时下注 翻/转/河 | 面对下注弃牌 翻/转/河 | 抢先下注  对手过牌后下注  面对下注加注  下注大小")
    for player in opponents():
        s = total.get(player.name)
        streets = (s.flop, s.turn, s.river)
        size = "  -  " if s.bet_size_pct is None else f"{s.bet_size_pct:.0f}% 底池"
        print(f"{player.name:<10} {percent(s.vpip)}  {percent(s.pfr)}  {percent(s.three_bet)} | "
              f"{'/'.join(percent(x.bet_initiative.value).strip() for x in streets):<16} | "
              f"{'/'.join(percent(x.fold_to_bet.value).strip() for x in streets):<14} | "
              f"{percent(s.lead.value)}    {percent(s.stab.value)}         {percent(s.raise_vs_bet.value)}       {size}")


if __name__ == "__main__":
    main()
