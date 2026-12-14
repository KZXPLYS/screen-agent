"""收集“翻牌时只剩两个人”的底池是怎么打到翻牌的，给翻牌数据生成用。

翻牌模型要学的局面应该和实战里遇到的一样，所以先在模拟器里打若干手牌，把每一次
“测试位和一个对手进入翻牌”时的情况记下来：翻牌前每个人做了什么、双方的位置、底池、筹码。
相同的过程只存一份，并记下出现了多少次。之后 gen_flop_data.py 从这里面抽，再配上随机的翻牌和对手统计。

不调用任何大模型，不用显卡。

运行方式（先 conda activate screen-agent）：
    python scripts/collect_flop_scenarios.py                      6 场、每场 2000 手、4 个进程
    python scripts/collect_flop_scenarios.py --sessions 2 --workers 2
"""

import argparse
import json
import multiprocessing
import time
from pathlib import Path

from screen_agent.paths import DATA_DIR
from screen_agent.tasks.poker.engine import Player, play_hand
from screen_agent.tasks.poker.gtopen_strategy import GTOpenPostflop
from screen_agent.tasks.poker.learn.ranges import is_in_position
from screen_agent.tasks.poker.learn.strategy import LearnedPreflop
from screen_agent.tasks.poker.spot import Move, Spot
from sim_match import opponents

HERO = "测试位"


class Capture(LearnedPreflop):
    """和“网络翻牌前”的打法完全相同，只是把进入翻牌时的情况记下来。"""

    def __init__(self) -> None:
        super().__init__()
        self.seen: list[dict] = []

    def _postflop(self, spot: Spot) -> Move:
        first_time = spot.street == "翻牌" and not any(
            a.street == "翻牌" and a.position == spot.position for a in spot.history)
        if first_time and GTOpenPostflop._usable(spot):
            rival = next(o for o in spot.opponents if not o.folded)
            self.seen.append({
                "preflop": [[a.position, a.kind, a.to_bb] for a in spot.history if a.street == "翻牌前"],
                "hero_position": spot.position,
                "rival_position": rival.position,
                "rival": rival.name.split("-")[0],
                # 和 gtopen_strategy.py 里建树时的算法相同
                "pot": spot.pot_bb - spot.bet_bb - rival.bet_bb,
                "stack": min(spot.stack_bb + spot.bet_bb, rival.stack_bb + rival.bet_bb),
                "hero_index": 1 if is_in_position(spot.position, rival.position) else 0,  # 0 先行动，1 后行动
            })
        return super()._postflop(spot)


def run_session(task: tuple[int, int, int]) -> list[dict]:
    session, hands, seed = task
    import torch

    torch.set_num_threads(1)
    strategy = Capture()
    players = [Player(HERO, strategy)] + opponents()
    for hand in range(hands):
        play_hand(players, button=hand % len(players), seed=seed * 1_000_003 + session * 100_003 + hand)
    return strategy.seen


def main() -> None:
    parser = argparse.ArgumentParser(description="收集两人底池进入翻牌时的情况")
    parser.add_argument("--hands", type=int, default=2000, help="每场打多少手（默认 2000）")
    parser.add_argument("--sessions", type=int, default=6, help="打多少场（默认 6）")
    parser.add_argument("--workers", type=int, default=4, help="同时运行的进程数（默认 4）")
    parser.add_argument("--seed", type=int, default=21, help="随机种子（默认 21，和对战、HUD 用的都不同）")
    parser.add_argument("--out", default=str(DATA_DIR / "flop" / "scenarios.json"), help="存到哪里")
    args = parser.parse_args()

    tasks = [(session, args.hands, args.seed) for session in range(args.sessions)]
    start = time.perf_counter()
    merged: dict[str, dict] = {}
    total = 0
    with multiprocessing.Pool(args.workers) as pool:
        for done, seen in enumerate(pool.imap_unordered(run_session, tasks), start=1):
            for item in seen:
                rival = item.pop("rival")
                key = json.dumps(item, ensure_ascii=False, sort_keys=True)
                entry = merged.setdefault(key, {**item, "count": 0, "rivals": {}})
                entry["count"] += 1
                entry["rivals"][rival] = entry["rivals"].get(rival, 0) + 1
                total += 1
            print(f"   {done}/{len(tasks)} 场  已用 {(time.perf_counter() - start) / 60:.1f} 分钟", flush=True)

    scenarios = sorted(merged.values(), key=lambda s: -s["count"])
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(scenarios, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{args.hands * args.sessions} 手牌里有 {total} 次两人底池进入翻牌，不同的过程 {len(scenarios)} 种，已保存到 {out}")
    print("\n次数  底池   筹码  测试位  翻牌前过程")
    for s in scenarios[:15]:
        line = " / ".join(f"{p} {k if k != 'raise' else f'加到{to:g}'}" for p, k, to in s["preflop"] if k != "fold")
        seat = "后行动" if s["hero_index"] else "先行动"
        print(f"{s['count']:>4}  {s['pot']:>5.1f}  {s['stack']:>5.1f}  {s['hero_position']:<3}{seat}  {line}")


if __name__ == "__main__":
    main()
