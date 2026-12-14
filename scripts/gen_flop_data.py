"""用 GTOpen 生成翻牌数据：很多个随机的翻牌局面，每个局面解一次，存下翻牌这条街每手牌的打法。

每个局面随机决定：
    翻牌前的过程   从 collect_flop_scenarios.py 收集的真实过程里抽（常见的过程抽到的机会多一些）
    翻牌          随机三张牌
    对手的入池率   15% 到 75% 之间，决定他的范围估计得多宽；范围的估计办法两种各占一半
    对手的统计     随机造一份（见 learn/flop_data.py 的 random_profile）；约七分之一的局面不给统计，解均衡打法

求解的做法和实战时完全相同。只用一个进程（两个进程同时用显卡时求解器退出过）。
每 --chunk 个局面存一个文件；中断后重新运行会跳过已经存好的文件，接着往下做。

运行方式（先 conda activate screen-agent；先运行过 collect_flop_scenarios.py）：
    python scripts/gen_flop_data.py --spots 40          先试 40 个
    python scripts/gen_flop_data.py --spots 3000        大批量（要十几个小时，显卡占满时屏幕会闪）
"""

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np

from screen_agent.paths import DATA_DIR
from screen_agent.tasks.poker.gtopen import GTOpenError
from screen_agent.tasks.poker.learn.flop_data import CARDS, FlopSolver, pack, profile_row, random_profile


def draw(seed: int, index: int, scenarios: list[dict], odds: list[float]) -> dict:
    """第 index 个局面的全部随机选择。只由 seed 和 index 决定，所以重新运行会得到同样的局面。"""
    rng = random.Random(f"flop-{seed}-{index}")
    scenario = rng.choices(range(len(scenarios)), odds)[0]
    return {
        "index": index, "scenario": scenario,
        "board": tuple(rng.sample(CARDS, 3)),
        "vpip": round(rng.uniform(0.15, 0.75), 3),
        "narrow": rng.random() < 0.5,
        "stats": random_profile(rng),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="用 GTOpen 生成翻牌数据")
    parser.add_argument("--spots", type=int, default=40, help="一共要多少个局面（默认 40）")
    parser.add_argument("--chunk", type=int, default=20, help="每多少个局面存一个文件（默认 20）")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--scenarios", default=str(DATA_DIR / "flop" / "scenarios.json"))
    parser.add_argument("--out", default=str(DATA_DIR / "flop" / "raw"), help="存到哪个目录")
    args = parser.parse_args()

    scenarios = json.loads(Path(args.scenarios).read_text(encoding="utf-8"))
    # 按出现次数的平方根抽：常见的过程多一些，少见的也轮得到
    odds = [s["count"] ** 0.5 for s in scenarios]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    solver = FlopSolver()
    start = time.perf_counter()
    done = failed = 0
    try:
        for first in range(0, args.spots, args.chunk):
            path = out / f"seed{args.seed}-{first:06d}.npz"
            if path.exists():
                print(f"{path.name} 已经有了，跳过", flush=True)
                continue
            spots = []
            for index in range(first, min(first + args.chunk, args.spots)):
                choice = draw(args.seed, index, scenarios, odds)
                scenario = scenarios[choice["scenario"]]
                try:
                    data = solver.solve(scenario, choice["board"], choice["vpip"], choice["narrow"], choice["stats"])
                except GTOpenError as error:
                    failed += 1
                    print(f"{index:>5}  解不了，跳过：{error}", flush=True)
                    continue
                initiative = solver.initiative(scenario)
                spots.append({
                    **data, "index": index, "scenario": choice["scenario"], "board": choice["board"],
                    "pot": scenario["pot"], "stack": scenario["stack"], "rival_seat": 1 - scenario["hero_index"],
                    "initiative": -1 if initiative is None else initiative,
                    "vpip": choice["vpip"], "narrow": choice["narrow"], "profile": profile_row(choice["stats"]),
                })
                done += 1
                kind = "均衡" if choice["stats"] is None else "看对手"
                print(f"{index:>5}  {''.join(choice['board'])}  底池 {scenario['pot']:>5.1f}  筹码 {scenario['stack']:>5.1f}  "
                      f"{kind:<3}  范围 {data['hands'][0]:>4}/{data['hands'][1]:>4} 手  决策点 {len(data['nodes']):>2}  "
                      f"误差 {data['exploit_pct']:.2f}%  用时 {data['seconds']:.1f}s", flush=True)
            if spots:
                np.savez_compressed(path, **pack(spots))
                print(f"-- 已保存 {path.name}（{path.stat().st_size / 1e6:.1f} MB）；"
                      f"总计已用 {(time.perf_counter() - start) / 60:.1f} 分钟", flush=True)
    finally:
        solver.close()
    print(f"完成：{done} 个局面，{failed} 个解不了，求解器中途退出 {solver.restarts} 次，"
          f"用时 {(time.perf_counter() - start) / 60:.1f} 分钟")


if __name__ == "__main__":
    main()
