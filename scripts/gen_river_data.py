"""批量生成河牌训练数据：多个进程同时求解，结果存成一个文件。

不调用大模型，不花钱，只占用处理器。

运行方式（先 conda activate screen-agent）：
    python scripts/gen_river_data.py                      2000 个局面
    python scripts/gen_river_data.py -n 5000 --seed 1     换一批局面，用于追加数据
    python scripts/gen_river_data.py --workers 6          少占几个核心

每个局面里对手会随机偏离均衡打法，答案是针对这种对手的打法，所以模型能学会按对手调整。

结果：
    data/river/river-exploit-seed<种子>.npz    输入、各动作频率、合规动作、每条数据属于哪个局面，
                                               以及均衡打法下“面对下注弃牌率”和“攻击频率”的平均值
    data/river/river-exploit-seed<种子>.jsonl  每个局面的说明和求解情况
"""

import argparse
import json
import multiprocessing
import time

import numpy as np

from screen_agent.paths import DATA_DIR
from screen_agent.tasks.poker.learn.river import single_raised_pot
from screen_agent.tasks.poker.learn.river_data import ACTIONS, RIVER_FEATURES, generate

LINES = [("BTN", "BB"), ("CO", "BB"), ("HJ", "BB"), ("UTG", "BB"), ("SB", "BB"), ("CO", "BTN")]


def main() -> None:
    parser = argparse.ArgumentParser(description="批量生成河牌训练数据")
    parser.add_argument("-n", "--count", type=int, default=2000, help="局面数量（默认 2000）")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rows", type=int, default=800, help="每个局面最多抽取多少条数据（默认 800）")
    parser.add_argument("--workers", type=int, default=4,
                        help="同时运行的进程数（默认 4；越多越快，但处理器越热、风扇越响）")
    args = parser.parse_args()

    # 双方的基础范围来自翻牌前网络，只需要在这里算一次；之后的求解进程不需要 PyTorch
    from screen_agent.tasks.poker.learn.strategy import PreflopPolicy

    policy = PreflopPolicy()
    lines = [single_raised_pot(policy, opener, caller) for opener, caller in LINES]

    out_dir = DATA_DIR / "river"
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks = [(index, args.seed, lines, args.rows) for index in range(args.count)]

    xs, ys, ms, spot_ids, failed = [], [], [], [], 0
    seconds, gaps, references = [], [], []
    start = time.perf_counter()
    print(f"{args.count} 个局面，{args.workers} 个进程，种子 {args.seed}", flush=True)

    with multiprocessing.Pool(args.workers) as pool, \
            open(out_dir / f"river-exploit-seed{args.seed}.jsonl", "w", encoding="utf-8") as log:
        for done, (index, arrays, info) in enumerate(pool.imap_unordered(generate, tasks, chunksize=2), start=1):
            if arrays is None:
                failed += 1
                log.write(json.dumps({"spot": index, "error": info}, ensure_ascii=False) + "\n")
            else:
                x, y, m = arrays
                xs.append(x); ys.append(y); ms.append(m)
                spot_ids.append(np.full(len(x), index, dtype=np.int32))
                seconds.append(info["seconds"]); gaps.append(info["exploitability_pct"])
                references += info["references"]
                log.write(json.dumps({"spot": index, "rows": len(x)} | info, ensure_ascii=False) + "\n")
            if done % 100 == 0 or done == args.count:
                elapsed = time.perf_counter() - start
                print(f"   {done}/{args.count}  已用 {elapsed / 60:.1f} 分钟，"
                      f"预计还要 {elapsed / done * (args.count - done) / 60:.1f} 分钟", flush=True)

    x, y, m, spot = (np.concatenate(parts) for parts in (xs, ys, ms, spot_ids))
    # 均衡打法下两项倾向的平均值：实战时拿对手的统计和它比，判断对手偏离了多少
    reference = np.mean(references, axis=0)
    out = out_dir / f"river-exploit-seed{args.seed}.npz"
    np.savez_compressed(out, x=x, y=y, mask=m, spot=spot, reference=reference,
                        features=np.array(RIVER_FEATURES), actions=np.array(ACTIONS))

    print(f"\n完成：{len(xs)} 个局面，{len(x)} 条数据，失败 {failed} 个，总用时 {(time.perf_counter() - start) / 60:.1f} 分钟")
    print(f"单个局面求解：平均 {np.mean(seconds):.1f} 秒，最长 {np.max(seconds):.1f} 秒")
    print(f"求解误差（占底池）：平均 {np.mean(gaps):.2f}%，最大 {np.max(gaps):.2f}%，"
          f"超过 0.5% 的局面 {int((np.array(gaps) > 0.5).sum())} 个")
    print(f"均衡打法下的平均值：面对下注弃牌 {reference[0]:.1%}，攻击频率 {reference[1]:.1%}")
    known = float((x[:, list(RIVER_FEATURES).index("有对手统计")] == 1).mean())
    print(f"其中 {known:.0%} 的数据带有对手偏离均衡的信息")
    print(f"数据文件 {out}（{out.stat().st_size / 1e6:.0f} MB）")


if __name__ == "__main__":
    main()
