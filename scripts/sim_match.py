"""策略对战：在本地模拟器里打很多手牌，比较不同策略的每百手盈利。

不调用任何大模型，不花钱。

牌桌是 6 人桌：0 号座位是“测试位”，轮流坐上要比较的策略；其余 5 个座位固定是
两个爱 3bet 的玩家、两个基线玩家和一个跟注站。每个策略打的是同一批牌
（同样的发牌、同样的庄家位），所以结果可以逐手相减，比较更公平。

运行方式（先 conda activate screen-agent）：
    python scripts/sim_match.py                              三个策略各打 2000 手
    python scripts/sim_match.py --hands 10000                手数越多，误差范围越小
    python scripts/sim_match.py --strategies 基线 网络翻牌前   只比较这两个
    python scripts/sim_match.py --strategies 网络翻牌前 "网络河牌（不看对手）" "网络河牌（看对手）"
    python scripts/sim_match.py --seed 1                     换一批牌
    python scripts/sim_match.py --hands 2000 --sessions 30 --workers 12   打 30 场、每场 2000 手，12 个进程同时跑
    python scripts/sim_match.py --strategies 网络翻牌前 "GTOpen 翻牌后" --sessions 3 --workers 2

“一场”相当于在一张桌子上连续打的一段：对手统计从零开始累计，场与场之间互不影响。
多打几场、每场手数不变，既能用多个进程同时跑，又保留了“统计慢慢积累”的过程。

可选的策略：
    基线         翻牌前查起手牌表，翻牌后按胜率和底池赔率
    基线+剥削    在基线上，对爱 3bet 的人放宽 4bet
    网络翻牌前   翻牌前用训练好的网络，翻牌后和基线相同（需要先训练出模型）
    网络河牌（不看对手）  在上一个的基础上，两人河牌局面用训练好的河牌网络，按均衡打
    网络河牌（看对手）    同上，但把对手的河牌统计交给网络，让它按对手的习惯调整
    GTOpen 翻牌后        翻牌前用网络；翻牌时只剩两个人的底池，翻牌、转牌、河牌都交给 GTOpen 求解器现算
                         （需要先在 WSL 里装好 GTOpen，见 README；用显卡，进程数不要超过 2）
    GTOpen 翻牌后（看对手）  同上，但把对手的统计交给求解器，让它按对手的习惯调整
    翻牌网络（看对手）      和上一个相同，但翻牌不用求解器，改问训练好的翻牌网络（需要先运行 scripts/train_flop.py）
    翻牌网络              同上，不看对手的统计
    查表翻牌前（针对）      翻牌后和“翻牌网络（看对手）”相同；翻牌前不问网络，改查 GTOpen 提前解好的打法表
                         （需要先运行 scripts/make_preflop_tables.py），完全按针对这桌对手的表打
    查表翻牌前（微调）      同上，以均衡表为主，掺三成针对表
    查表翻牌前（均衡）      同上，完全按均衡表打，不看对手
    “查表”的几个策略后面可以加 @目录名，指定用 data/preflop/ 下的哪一套表，例如 "查表翻牌前（微调）@stacks_bucket"

每个人的筹码默认都是 100 个大盲，每手牌重置。加 --stacks 可以让每个人带不同的筹码（仍然每手重置）：
    python scripts/sim_match.py --strategies "查表翻牌前（微调）" --stacks 100 35 230 140 100 55 --hud data/hud/sim_table.json

求解器的对战很慢，可以分几次跑：加 --save 把每手牌的结果存下来，下次用 --with 读进来一起比较
（必须是同样的手数、场数和种子，这样才是同一批牌）：
    python scripts/sim_match.py --strategies 网络翻牌前 "翻牌网络（看对手）" --sessions 3 --hud data/hud/sim_table.json --save data/match/net.json
    python scripts/sim_match.py --strategies "GTOpen 翻牌后（看对手）" --sessions 3 --hud data/hud/sim_table.json --with data/match/net.json

对手的统计默认从第一手牌开始累计。加上 --hud data/hud/sim_table.json（先用 scripts/make_hud.py 生成）
就能开局载入每个对手的完整统计，相当于一坐下就能看到 HUD：
    python scripts/sim_match.py --strategies 网络翻牌前 "GTOpen 翻牌后（看对手）" --sessions 3 --workers 2 --hud data/hud/sim_table.json
"""

import argparse
import json
import math
import multiprocessing
import time
from pathlib import Path

from screen_agent.tasks.poker.engine import Player, play_hand
from screen_agent.tasks.poker.stats import StatsTracker
from screen_agent.tasks.poker.strategies import Baseline, CallingStation, Exploit, Maniac


def learned_preflop():
    # 用到时才导入：没装 PyTorch 也能比较其他策略
    from screen_agent.tasks.poker.learn.strategy import LearnedPreflop

    return LearnedPreflop()


def learned_river():
    from screen_agent.tasks.poker.learn.strategy import LearnedRiver

    return LearnedRiver()


def learned_river_no_stats():
    from screen_agent.tasks.poker.learn.strategy import LearnedRiverNoStats

    return LearnedRiverNoStats()


def gtopen_postflop():
    from screen_agent.tasks.poker.gtopen_strategy import GTOpenPostflop

    return GTOpenPostflop()


def gtopen_exploit():
    from screen_agent.tasks.poker.gtopen_strategy import GTOpenExploit

    return GTOpenExploit()


def flopnet_exploit():
    from screen_agent.tasks.poker.flopnet_strategy import FlopNetExploit

    return FlopNetExploit()


def flopnet_postflop():
    from screen_agent.tasks.poker.flopnet_strategy import FlopNetPostflop

    return FlopNetPostflop()


def _table_strategy(class_name: str, tables: str | None):
    from screen_agent.paths import DATA_DIR
    from screen_agent.tasks.poker import preflop_table_strategy

    directory = DATA_DIR / "preflop" / tables if tables else None  # 不指定时用默认的那套表
    return getattr(preflop_table_strategy, class_name)(tables=directory)


def table_preflop(tables: str | None = None):
    return _table_strategy("TablePreflop", tables)


def table_preflop_mixed(tables: str | None = None):
    return _table_strategy("TablePreflopMixed", tables)


def table_preflop_equilibrium(tables: str | None = None):
    return _table_strategy("TablePreflopEquilibrium", tables)


STRATEGIES = {"基线": Baseline, "基线+剥削": Exploit, "网络翻牌前": learned_preflop,
              "网络河牌（不看对手）": learned_river_no_stats, "网络河牌（看对手）": learned_river,
              "GTOpen 翻牌后": gtopen_postflop, "GTOpen 翻牌后（看对手）": gtopen_exploit,
              "翻牌网络": flopnet_postflop, "翻牌网络（看对手）": flopnet_exploit,
              "查表翻牌前（均衡）": table_preflop_equilibrium, "查表翻牌前（微调）": table_preflop_mixed,
              "查表翻牌前（针对）": table_preflop}
# 不指定时默认比较的策略：不包括需要另外安装求解器的那几个
DEFAULT_STRATEGIES = [name for name in STRATEGIES if not name.startswith(("GTOpen", "翻牌网络", "查表"))]


def opponents() -> list[Player]:
    return [
        Player("爱3bet-1", Maniac()),
        Player("基线-1", Baseline()),
        Player("跟注站", CallingStation()),
        Player("爱3bet-2", Maniac()),
        Player("基线-2", Baseline()),
    ]


def per_100(values: list[float]) -> tuple[float, float]:
    """每百手盈利（大盲）和 95% 误差范围。"""
    n = len(values)
    mean = sum(values) / n
    variance = sum((v - mean) ** 2 for v in values) / (n - 1)
    return mean * 100, 1.96 * math.sqrt(variance / n) * 100


def percent(rate: float | None) -> str:
    return "  -  " if rate is None else f"{rate:5.0%}"


def street_triple(stats, field: str) -> str:
    """翻牌 / 转牌 / 河牌三条街的同一项统计，写在一起。"""
    return "/".join(percent(getattr(street, field).value).strip() for street in (stats.flop, stats.turn, stats.river))


def print_postflop(title: str, rows: list[tuple[str, object]]) -> None:
    print(f"\n--- {title} ---")
    print("（CB 持续下注，FCB 面对持续下注弃牌，WT 打到摊牌，WSD 摊牌时赢；攻击和弃牌按 翻牌/转牌/河牌 分开）")
    print("玩家          CB    FCB     WT    WSD   攻击频率        面对下注弃牌")
    for name, s in rows:
        print(f"{name:<10} {percent(s.cbet.value)}  {percent(s.fold_to_cbet.value)}  {percent(s.wtsd.value)}  "
              f"{percent(s.wsd.value)}   {street_triple(s, 'aggression'):<14}  {street_triple(s, 'fold_to_bet')}")


def make_strategy(name: str):
    """按名字建一个策略。“查表”的几个策略可以在名字后面加 @目录名，指定用 data/preflop/ 下的哪一套表。"""
    base, _, tables = name.partition("@")
    return STRATEGIES[base](tables) if tables else STRATEGIES[base]()


def run_session(task: tuple[str, int, int, int, str | None, list[float] | None]):
    """打一场：一个策略坐测试位，连续打若干手。给多进程用，所以参数打包成一个元组。"""
    name, session, hands, seed, hud, stacks = task
    try:
        import torch

        torch.set_num_threads(1)  # 每个进程只用一个线程，避免多个进程互相抢处理器
    except ImportError:
        pass

    strategy = make_strategy(name)
    players = [Player("测试位", strategy)] + opponents()
    stats = StatsTracker()
    if hud:
        # 开局就载入对手已有的统计，相当于一坐下就能看到每个人的 HUD
        stats.merge(json.loads(Path(hud).read_text(encoding="utf-8")), skip=("测试位",))
    wins, illegal = [], 0
    try:
        for hand in range(hands):
            # 第 0 场、种子 0 时，牌的种子就是手数序号，和单场运行的结果完全一致
            result = play_hand(players, button=hand % len(players),
                               seed=seed * 1_000_003 + session * 100_003 + hand, stats=stats,
                               stacks_bb=stacks)
            wins.append(result.payoffs_bb[0])
            illegal += result.illegal_moves
    finally:
        if hasattr(strategy, "close"):
            strategy.close()  # 关掉这个策略自己启动的求解器
    counters = strategy.counters() if hasattr(strategy, "counters") else None
    return name, session, wins, illegal, getattr(strategy, "river_decisions", None), stats, counters


def main() -> None:
    parser = argparse.ArgumentParser(description="在模拟器里比较不同策略的每百手盈利")
    parser.add_argument("--hands", type=int, default=2000, help="每场打多少手（默认 2000）")
    parser.add_argument("--sessions", type=int, default=1, help="打多少场（默认 1）")
    parser.add_argument("--workers", type=int, default=1, help="同时运行的进程数（默认 1）")
    parser.add_argument("--seed", type=int, default=0, help="随机种子（默认 0）")
    parser.add_argument("--strategies", nargs="+", default=DEFAULT_STRATEGIES,
                        help="要比较的策略，第一个作为参照（默认是除 GTOpen 以外的全部）")
    parser.add_argument("--stacks", nargs=6, type=float, metavar="大盲数",
                        help="每个人每手牌开始时的筹码：先是测试位，然后是 5 个对手（按上面的顺序）；不给就都是 100")
    parser.add_argument("--hud", help="开局就载入的对手统计文件（用 scripts/make_hud.py 生成）；不给就从第一手牌开始累计")
    parser.add_argument("--save", help="把每个策略每手牌的结果存到这个文件，以后可以用 --with 读进来一起比较")
    parser.add_argument("--with", dest="earlier", nargs="+", default=[],
                        help="以前用 --save 存下的结果；必须是同样的手数、场数、种子和 HUD")
    args = parser.parse_args()
    if args.hands < 2 or args.sessions < 1 or args.workers < 1:
        parser.error("每场至少 2 手，至少 1 场，至少 1 个进程")
    for name in args.strategies:
        base, _, tables = name.partition("@")
        if base not in STRATEGIES or (tables and not base.startswith("查表")):
            parser.error(f"没有这个策略：{name}。可选的有：{'、'.join(STRATEGIES)}")
    if args.hud and not Path(args.hud).is_file():
        parser.error(f"找不到 {args.hud}，先运行 python scripts/make_hud.py")

    tasks = [(name, session, args.hands, args.seed, args.hud, args.stacks)
             for session in range(args.sessions) for name in args.strategies]
    start = time.perf_counter()
    finished = []
    if args.workers == 1:
        finished = [run_session(task) for task in tasks]
    else:
        print(f"{len(tasks)} 场对战，{args.workers} 个进程", flush=True)
        with multiprocessing.Pool(args.workers) as pool:
            for done, outcome in enumerate(pool.imap_unordered(run_session, tasks), start=1):
                finished.append(outcome)
                if done % max(1, len(tasks) // 10) == 0 or done == len(tasks):
                    elapsed = time.perf_counter() - start
                    print(f"   {done}/{len(tasks)} 场  已用 {elapsed / 60:.1f} 分钟，"
                          f"预计还要 {elapsed / done * (len(tasks) - done) / 60:.1f} 分钟", flush=True)

    # 按场次排好再拼起来：这样不同策略的第 n 个数字对应的是同一手牌，才能逐手相减
    finished.sort(key=lambda outcome: outcome[1])
    results: dict[str, list[float]] = {name: [] for name in args.strategies}
    trackers: dict[str, StatsTracker] = {}
    river_used: dict[str, int] = {}
    illegal_total: dict[str, int] = {}
    counter_total: dict[str, dict[str, float]] = {}
    for name, session, wins, illegal, used, stats, counters in finished:
        for key, value in (counters or {}).items():
            # 各场的计数加在一起；“最长一次……”这类取各场里最大的
            before = counter_total.setdefault(name, {}).get(key, 0)
            counter_total[name][key] = max(before, value) if key.startswith("最长") else before + value
        results[name] += wins
        illegal_total[name] = illegal_total.get(name, 0) + illegal
        if used is not None:
            river_used[name] = river_used.get(name, 0) + used
        if session == 0:
            trackers[name] = stats

    total_hands = args.hands * args.sessions
    setting = {"hands": args.hands, "sessions": args.sessions, "seed": args.seed, "hud": args.hud}
    if args.stacks:
        setting["stacks"] = args.stacks  # 筹码都是 100 时不写这一项，这样以前存下的结果还能读进来比较
    names = list(args.strategies)
    for path in args.earlier:
        saved = json.loads(Path(path).read_text(encoding="utf-8"))
        if saved["setting"] != setting:
            parser.error(f"{path} 不是同一批牌：它的设置是 {saved['setting']}，这次是 {setting}")
        for name, wins in saved["wins"].items():
            if name not in results:
                results[name] = wins
                names.insert(len(names) - len(args.strategies), name)  # 以前存下的排在前面，作为参照
                counter_total[f"{name}（来自 {Path(path).name}）"] = saved["counters"].get(name) or {}
    if args.save:
        out = Path(args.save)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"setting": setting, "wins": {name: results[name] for name in args.strategies},
                                   "counters": counter_total}, ensure_ascii=False), encoding="utf-8")
        print(f"每手牌的结果已存到 {out}")
    print(f"每个策略 {total_hands} 手（{args.sessions} 场，每场 {args.hands} 手），种子 {args.seed}，"
          f"用时 {(time.perf_counter() - start) / 60:.1f} 分钟")
    if args.stacks:
        print("每手牌开始时的筹码（大盲）：测试位 " + f"{args.stacks[0]:g}，"
              + "，".join(f"{player.name} {stack:g}" for player, stack in zip(opponents(), args.stacks[1:])))
    if args.hud:
        print(f"对手的统计开局就从 {args.hud} 载入（下面“对手的统计”里的手数包含载入的部分）")
    for name, used in river_used.items():
        print(f"{name}：河牌网络一共做了 {used} 次决定")
    for name, counters in counter_total.items():
        print(f"{name}：" + "，".join(f"{key} {value:.1f}" if key.startswith("最长") else f"{key} {value:.0f}"
                                     for key, value in counters.items()))
    for name, count in illegal_total.items():
        if count:
            print(f"注意：{name} 有 {count} 次不合规的动作被自动改正")

    print("\n--- 测试位的每百手盈利（单位：大盲，± 后面是 95% 误差范围）---")
    for name in names:
        wins = results[name]
        mean, margin = per_100(wins)
        print(f"{name:<12} {mean:+7.1f} ± {margin:.1f}")

    if len(names) > 1:
        print("\n--- 同一批牌逐手相减：后者比前者每百手多赢多少 ---")
        for i, first in enumerate(names):
            for second in names[i + 1 :]:
                diff, margin = per_100([b - a for a, b in zip(results[first], results[second])])
                verdict = "差距在误差范围以内，还不能下结论" if abs(diff) <= margin else "差距超出误差范围"
                print(f"{second} 比 {first}：{diff:+.1f} ± {margin:.1f}   {verdict}")

    print("\n--- 测试位坐不同策略时，它自己的统计（第 1 场）---")
    print("策略        手数   VPIP    PFR   3bet    ATS")
    for name in args.strategies:
        s = trackers[name].get("测试位")
        print(f"{name:<10} {s.hands:>5}  {percent(s.vpip)}  {percent(s.pfr)}  {percent(s.three_bet)}  {percent(s.ats)}")

    last = args.strategies[-1]
    print(f"\n--- 对手的统计（“{last}”的第 1 场）---")
    print("玩家        手数   VPIP    PFR   3bet    ATS")
    for player in opponents():
        s = trackers[last].get(player.name)
        print(f"{player.name:<10} {s.hands:>5}  {percent(s.vpip)}  {percent(s.pfr)}  "
              f"{percent(s.three_bet)}  {percent(s.ats)}")

    print_postflop(f"翻牌后的统计（“{last}”的第 1 场）",
                   [(last + "（测试位）", trackers[last].get("测试位"))]
                   + [(player.name, trackers[last].get(player.name)) for player in opponents()])


if __name__ == "__main__":
    main()
