"""核对实战用的翻牌网络（learn/flop_policy.py）和训练时的做法一致。

    1. 决策点：自己按规则列出的翻牌决策点（谁行动、底池、能做哪些动作、下注到多少、是不是全押），
       和求解器在 3000 个局面里实际建出来的逐个对比。
    2. 打法：拿数据里的若干个局面，按实战的做法从头算一遍输入、问网络，和求解器的答案对比。
       这些局面大多是训练时见过的，所以频率差应该很小（几个百分点）；如果很大，说明实战和训练的输入对不上。

运行方式（先 conda activate screen-agent）：
    python scripts/check_flop_policy.py
"""

import argparse
import time

import numpy as np

from screen_agent.paths import DATA_DIR
from screen_agent.tasks.poker.learn.flop_data import CARDS, PROFILE_FIELDS, SLOT, read_raw
from screen_agent.tasks.poker.learn.flop_policy import FlopPolicy, flop_tree


def check_tree(files) -> None:
    spots = nodes = wrong = 0
    for file in files:
        data = np.load(file)
        for spot in range(len(data["index"])):
            tree = flop_tree(float(data["pot"][spot]), float(data["stack"][spot]))
            mine = np.flatnonzero(data["node_spot"] == spot)
            spots += 1
            bad = {str(data["node_path"][n]) for n in mine} != set(tree)
            for n in mine:
                nodes += 1
                node = tree.get(str(data["node_path"][n]))
                if node is None:
                    continue
                available = np.zeros(3, dtype=bool)
                available[[SLOT[a["kind"]] for a in node["actions"]]] = True
                bigger = [a for a in node["actions"] if a["kind"] in ("bet", "raise")]
                same = (node["player"] == data["node_player"][n] and abs(node["pot"] - data["node_pot"][n]) < 0.01
                        and np.abs(np.array(node["put"]) - data["node_put"][n]).max() < 0.01
                        and (available == data["node_available"][n]).all()
                        and abs((bigger[0]["amount"] if bigger else 0.0) - data["node_bet_to"][n]) < 0.01
                        and (bool(bigger) and bigger[0]["label"] == "All-in") == bool(data["node_allin"][n]))
                bad = bad or not same
            wrong += bad
    print(f"决策点：{spots} 个局面、{nodes} 个决策点，和求解器建的树不一致的局面 {wrong} 个")


def check_strategy(files, count: int) -> None:
    policy = FlopPolicy()
    gaps, seconds = [], []
    data = read_raw(files[len(files) // 2])
    for spot in range(min(count, len(data["index"]))):
        mine = np.flatnonzero(data["node_spot"] == spot)
        root = next(n for n in mine if data["node_path"][n] == "")
        row = data["profile"][spot]
        profile = None
        if row[0] >= 0:
            value = dict(zip(PROFILE_FIELDS, map(float, row)))
            profile = {"cbet": [value["cbet_flop"], value["cbet_turn"], value["cbet_river"]],
                       "fold_to_bet": [value["fold_flop"], value["fold_turn"], value["fold_river"]],
                       "raise_bet": value["raise_bet"], "lead": value["lead"], "stab": value["stab"],
                       "donk": value["stab"], "bet_size": "max"}
            if value["bet_pct"] >= 0:
                profile["bet_pct"] = value["bet_pct"]
        initiative = int(data["initiative"][spot])
        started = time.perf_counter()
        solution = policy.evaluate(tuple(CARDS[c] for c in data["board"][spot]), data["node_reach"][root],
                                   float(data["pot"][spot]), float(data["stack"][spot]), int(data["rival_seat"][spot]),
                                   None if initiative < 0 else initiative, profile)
        seconds.append(time.perf_counter() - started)
        for n in mine:
            player = int(data["node_player"][n])
            reach = data["node_reach"][n][player]
            if reach.sum() <= 0 or data["node_reach"][n][1 - player].sum() < 1e-4 * data["node_reach"][root][1 - player].sum():
                continue  # 对手走不到的决策点，求解器的答案没有意义
            answer = data["node_strategy"][n].astype(np.float32)
            gap = np.abs(solution.nodes[str(data["node_path"][n])]["strategy"] - answer).sum(1) / 2
            gaps.append(float((gap * reach).sum() / reach.sum()) * 100)
    print(f"打法：{count} 个局面（大多是训练时见过的）、{len(gaps)} 个决策点，和求解器的频率差平均 {np.mean(gaps):.1f} 个百分点")
    print(f"用时：第一个局面 {seconds[0]:.2f} 秒（含载入），之后平均每个 {np.mean(seconds[1:]):.3f} 秒，最长 {max(seconds[1:]):.3f} 秒")


def main() -> None:
    parser = argparse.ArgumentParser(description="核对实战用的翻牌网络")
    parser.add_argument("--spots", type=int, default=20)
    args = parser.parse_args()
    files = sorted((DATA_DIR / "flop" / "raw").glob("*.npz"))
    check_tree(files)
    check_strategy(files, args.spots)


if __name__ == "__main__":
    main()
