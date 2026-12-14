"""看一眼 gen_flop_data.py 生成的翻牌数据：有多少、每个局面花多久、数据长什么样。

运行方式：
    python scripts/flop_data_summary.py                 看 data/flop/raw 里的全部文件
    python scripts/flop_data_summary.py --plan 3000     顺便估算生成 3000 个局面要多久、占多大
"""

import argparse
from pathlib import Path

import numpy as np

from screen_agent.paths import DATA_DIR
from screen_agent.tasks.poker.learn.flop_data import CARDS, PROFILE_FIELDS, read_raw


def quantiles(values: np.ndarray) -> str:
    return f"中位 {np.median(values):.1f} / 九成以内 {np.quantile(values, 0.9):.1f} / 最长 {values.max():.1f}"


def main() -> None:
    parser = argparse.ArgumentParser(description="翻牌数据概况")
    parser.add_argument("--dir", default=str(DATA_DIR / "flop" / "raw"))
    parser.add_argument("--plan", type=int, default=0, help="按现在的速度估算生成这么多个局面的用时和大小")
    args = parser.parse_args()

    files = sorted(Path(args.dir).glob("*.npz"))
    if not files:
        print("还没有数据，先运行 python scripts/gen_flop_data.py")
        return
    parts = [read_raw(f) for f in files]
    size_mb = sum(f.stat().st_size for f in files) / 1e6

    def spot(key: str) -> np.ndarray:
        return np.concatenate([p[key] for p in parts])

    offsets = np.cumsum([0] + [len(p["index"]) for p in parts[:-1]])
    node_spot = np.concatenate([p["node_spot"] + o for p, o in zip(parts, offsets)])
    player = spot("node_player")
    strategy = spot("node_strategy").astype(np.float32)
    reach = spot("node_reach")
    available = spot("node_available")
    paths = spot("node_path")
    profile = spot("profile")
    seconds = spot("seconds")
    spots = len(seconds)
    profiled = profile[:, 0] >= 0

    acting = reach[np.arange(len(player)), player]  # 行动方每手牌走到这个决策点的可能性
    live = acting > 1e-4
    rows = int(live.sum())
    print(f"{len(files)} 个文件，{spots} 个局面，{len(player)} 个决策点，{rows} 条“某手牌在某个决策点的打法”，共 {size_mb:.1f} MB")
    print(f"每个局面：决策点 {len(player) / spots:.1f} 个，数据 {rows / spots:.0f} 条，{size_mb / spots:.2f} MB")
    print(f"看对手的局面 {int(profiled.sum())} 个，均衡的 {int((~profiled).sum())} 个")

    print("\n每个局面的用时（秒，含建树和取数据）")
    print(f"  全部    {quantiles(seconds)}   平均 {seconds.mean():.1f}")
    if profiled.any():
        print(f"  看对手  {quantiles(seconds[profiled])}   平均 {seconds[profiled].mean():.1f}")
    if (~profiled).any():
        print(f"  均衡    {quantiles(seconds[~profiled])}   平均 {seconds[~profiled].mean():.1f}")
    print(f"  其中取数据平均 {(seconds - spot('solve_seconds')).mean():.1f} 秒")
    hands = spot("hands").astype(np.float32)
    wide = hands.sum(1) > np.median(hands.sum(1))
    print(f"  双方范围合计多于 {np.median(hands.sum(1)):.0f} 手的局面平均 {seconds[wide].mean():.1f} 秒，其余 {seconds[~wide].mean():.1f} 秒")
    print(f"求解误差（占底池）：{quantiles(spot('exploit_pct'))}")
    if profiled.any():
        print(f"对手统计的目标值和求解器实际调到的值，最大差距（百分点）：{quantiles(spot('lock_gap')[profiled])}")
    print(f"显存估计（MB）：{quantiles(spot('vram_mb'))}")

    # 打法有多“纯”：一手牌在一个决策点上只做一个动作（频率超过 95%）的比例
    top = strategy.max(-1)[live]
    weight = acting[live]
    print(f"\n只做一个动作的比例（按走到这里的可能性加权）：{(weight * (top > 0.95)).sum() / weight.sum():.0%}")
    for name, mask in (("看对手的局面", profiled[node_spot]), ("均衡的局面", ~profiled[node_spot])):
        m = mask[:, None] & live
        if m.any():
            print(f"  {name}：{(acting[m] * (strategy.max(-1)[m] > 0.95)).sum() / acting[m].sum():.0%}")

    print("\n各个决策点（路线里的数字是依次选了第几个动作；没人下注时 0 过牌 1 下注，面对下注时 0 弃牌 1 跟注 2 加注）")
    print("路线     出现次数  轮到谁  平均走到这里的牌  弃牌   过牌/跟注  下注/加注")
    for path in sorted(set(paths), key=lambda p: (len(p), p)):
        mask = paths == path
        w = acting[mask]
        freq = (w[..., None] * strategy[mask]).sum((0, 1)) / max(w.sum(), 1e-9)
        can = available[mask].any(0)  # 有的局面里这个点还能加注（全押），有的不能
        shown = "  ".join(f"{f:>7.0%}" if ok else "      -" for f, ok in zip(freq, can))
        print(f"{path or '(开始)':<8}{int(mask.sum()):>7}   {'先' if player[mask][0] == 0 else '后'}行动   {live[mask].sum(1).mean():>8.0f} 手   {shown}")

    # 检查：对手统计有没有反映到打法上
    if profiled.sum() >= 8:
        root = paths == ""
        rival_seat = spot("rival_seat")
        fold_flop = profile[:, PROFILE_FIELDS.index("fold_flop")]
        cbet_flop = profile[:, PROFILE_FIELDS.index("cbet_flop")]
        print("\n检查：统计有没有反映到打法上（只看“看对手”的局面）")
        # 1. 对手是先行动的一方、翻牌有主动权时，他在第一个决策点的下注率应该接近统计里的数字
        rows_ = [(cbet_flop[s], (acting[n][:, None] * strategy[n]).sum(0)[2] / acting[n].sum())
                 for n in np.flatnonzero(root) for s in [node_spot[n]]
                 if profiled[s] and rival_seat[s] == 0 and spot("initiative")[s] == 0]
        if rows_:
            gap = np.mean([abs(a - b * 100) for a, b in rows_])
            print(f"  对手先行动且有主动权的 {len(rows_)} 个局面：他的下注率和统计里“有主动权时下注率”平均相差 {gap:.1f} 个百分点")
        # 2. 我先下注以后，对手的弃牌率应该接近统计里的数字
        faced = [(fold_flop[s], (acting[n][:, None] * strategy[n]).sum(0)[0] / acting[n].sum())
                 for n in np.flatnonzero(paths == "1") for s in [node_spot[n]] if profiled[s] and rival_seat[s] == 1]
        if faced:
            gap = np.mean([abs(a - b * 100) for a, b in faced])
            print(f"  我先下注的 {len(faced)} 个局面：对手的弃牌率和统计里“面对下注弃牌率”平均相差 {gap:.1f} 个百分点")
        # 3. 我先行动时的下注率，按对手弃牌率从低到高分四组。两头都会比中间高：
        #    对手不弃牌时拿更多的牌下注拿价值，对手爱弃牌时多诈唬，所以不是一条单调的线
        mine = [(fold_flop[s], (acting[n][:, None] * strategy[n]).sum(0)[2] / acting[n].sum())
                for n in np.flatnonzero(root) for s in [node_spot[n]] if profiled[s] and rival_seat[s] == 1]
        if len(mine) >= 8:
            x, y = np.array(mine).T
            group = np.searchsorted(np.quantile(x, [0.25, 0.5, 0.75]), x)
            shown = "，".join(f"弃牌率约 {x[group == g].mean():.0f}% 时 {y[group == g].mean():.0%}" for g in range(4))
            print(f"  我先行动的 {len(mine)} 个局面，我的下注率：{shown}")
        calm = [(acting[n][:, None] * strategy[n]).sum(0)[2] / acting[n].sum()
                for n in np.flatnonzero(root) for s in [node_spot[n]] if not profiled[s] and rival_seat[s] == 1]
        if calm:
            print(f"  对照：均衡的 {len(calm)} 个局面里我先行动的下注率 {np.mean(calm):.0%}")

    board = spot("board")
    print("\n前 5 个局面的翻牌：", "  ".join("".join(CARDS[c] for c in b) for b in board[:5]))
    if args.plan:
        hours = seconds.mean() * args.plan / 3600
        print(f"\n按现在的速度，{args.plan} 个局面大约要 {hours:.1f} 小时，占 {size_mb / spots * args.plan / 1000:.1f} GB，"
              f"得到约 {rows / spots * args.plan / 1e6:.1f} 百万条数据")


if __name__ == "__main__":
    main()
