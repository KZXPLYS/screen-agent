"""核对翻牌模型的输入算得对不对。

    1. 牌力：随机发很多组 5、6、7 张牌，两两比大小，和 pokerkit 这个库的结果对比。
    2. 胜率：翻牌开始时，先行动一方每手牌对对方范围的胜率，和求解器在生成数据时给出的数字对比。
       （求解器的数字只用来核对，不进模型的输入。）
    3. 用时：算一个局面的全部输入要多久。

运行方式（先 conda activate screen-agent）：
    python scripts/check_flop_features.py
"""

import argparse
import random
import time

import numpy as np
import torch
from pokerkit import Deck, StandardHighHand

from screen_agent.paths import DATA_DIR
from screen_agent.tasks.poker.learn.flop_data import CARDS, read_raw
from screen_agent.tasks.poker.learn.flop_features import _card_sets, hand_features, score


def check_scores(device: str, groups: int) -> None:
    deck = {repr(card): card for card in Deck.STANDARD}
    rng = random.Random(0)
    wrong = total = 0
    for size in (5, 6, 7):
        hands = [rng.sample(range(52), size) for _ in range(groups)]
        mine = score(*_card_sets(torch.tensor(hands, device=device))).tolist()
        theirs = [StandardHighHand.from_game([deck[CARDS[c]] for c in h[:2]], [deck[CARDS[c]] for c in h[2:]])
                  for h in hands]
        for a in range(0, groups - 1, 2):
            expected = (theirs[a] > theirs[a + 1]) - (theirs[a] < theirs[a + 1])
            got = (mine[a] > mine[a + 1]) - (mine[a] < mine[a + 1])
            wrong += expected != got
            total += 1
        # 另外专门比一批同牌型的牌：随机发牌时大多数比较是不同牌型之间的，容易比对
        by_kind: dict[int, list[int]] = {}
        for index, value in enumerate(mine):
            by_kind.setdefault(value >> 26, []).append(index)
        for members in by_kind.values():
            for a, b in zip(members[::2], members[1::2]):
                expected = (theirs[a] > theirs[b]) - (theirs[a] < theirs[b])
                got = (mine[a] > mine[b]) - (mine[a] < mine[b])
                wrong += expected != got
                total += 1
    print(f"牌力：比了 {total} 对，和 pokerkit 不一致的 {wrong} 对")


def check_equity(device: str, spots: int) -> None:
    data = read_raw(sorted((DATA_DIR / "flop" / "raw").glob("*.npz"))[0])
    gaps, seconds = [], []
    for spot in range(min(spots, len(data["index"]))):
        root = int(np.flatnonzero((data["node_spot"] == spot) & (data["node_path"] == ""))[0])
        weights = torch.tensor(data["node_reach"][root], device=device)
        board = torch.tensor(data["board"][spot].astype(np.int64), device=device)
        if device == "cuda":
            torch.cuda.synchronize()
        started = time.perf_counter()
        features = hand_features(board, weights)
        if device == "cuda":
            torch.cuda.synchronize()
        seconds.append(time.perf_counter() - started)
        actor = int(data["node_player"][root])
        mine = features["seat"][actor, :, 1].cpu().numpy()
        theirs = data["node_eq"][root].astype(np.float32)
        live = (data["node_reach"][root][actor] > 0) & (theirs >= 0)
        gaps.append(np.abs(mine[live] - theirs[live]))
    gaps = np.concatenate(gaps)
    print(f"胜率：{spots} 个局面、{len(gaps)} 手牌，和求解器给的数字平均相差 {gaps.mean() * 100:.2f} 个百分点，"
          f"最大 {gaps.max() * 100:.2f}")
    print(f"用时：第一个局面 {seconds[0]:.2f} 秒（含准备查表），之后平均每个 {np.mean(seconds[1:]):.3f} 秒")


def main() -> None:
    parser = argparse.ArgumentParser(description="核对翻牌模型的输入")
    parser.add_argument("--groups", type=int, default=20000, help="每种张数随机发多少组牌")
    parser.add_argument("--spots", type=int, default=20)
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"设备 {device}")
    check_scores(device, args.groups)
    check_equity(device, args.spots)


if __name__ == "__main__":
    main()
