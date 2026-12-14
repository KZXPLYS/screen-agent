"""训练翻牌的策略网络，并在没参与训练的局面上和求解器的答案对比。

数据来自 scripts/gen_flop_data.py：每个局面是求解器解出的翻牌这条街，最多 10 个决策点，
每个决策点上行动方每一手牌三个动作（弃牌 / 过牌或跟注 / 下注或加注）的频率。
网络的输入见 src/screen_agent/tasks/poker/learn/flop_features.py。

运行方式（先 conda activate screen-agent，用显卡）：
    python scripts/train_flop.py                              # 用全部局面训练
    python scripts/train_flop.py --train-spots 500 1000 2000 0  # 依次用这么多个局面各训练一次（0 表示全部），看数据够不够

第一次运行要先算每个局面的输入（约 5 分钟），算好后存在 data/flop/features.npz，之后直接读。

结果：
    data/models/flop_policy.pt   最后一次训练出的模型
"""

import argparse
import time
from types import SimpleNamespace

import numpy as np
import torch

from screen_agent.paths import DATA_DIR
from screen_agent.tasks.poker.learn.flop_data import PROFILE_FIELDS, read_raw
from screen_agent.tasks.poker.learn.flop_features import (CONTEXT_DIM, HAND_DIM, HAND_STATIC_DIM, PATHS,
                                                          context_features, hand_features, range_shape)
from screen_agent.tasks.poker.learn.model import FlopNet

MAX_LOCK_GAP = 5.0  # 求解器没能把对手某项统计调到位、差距超过这么多个百分点的局面不用（题目和答案对不上）
MIN_REACH = 1e-4  # 一手牌走到某个决策点的可能性低于这个数，就不算一条数据
# “局面的部分”里和对手统计有关的列：有没有统计、有没有下注尺度、10 项统计。用来做“不看对手”的对照

def profile_columns(context_dim: int) -> list[int]:
    return [23 + 5, 23 + 14, *range(context_dim - len(PROFILE_FIELDS), context_dim)]


def load_raw() -> dict[str, np.ndarray]:
    files = sorted((DATA_DIR / "flop" / "raw").glob("*.npz"))
    if not files:
        raise SystemExit("还没有数据，先运行 python scripts/gen_flop_data.py")
    parts = [read_raw(f) for f in files]
    offsets = np.cumsum([0] + [len(p["index"]) for p in parts[:-1]])
    data = {key: np.concatenate([p[key] for p in parts]) for key in parts[0] if key != "node_spot"}
    data["node_spot"] = np.concatenate([p["node_spot"] + o for p, o in zip(parts, offsets)])
    return data


def spot_features(data: dict[str, np.ndarray], device: str) -> dict[str, np.ndarray]:
    """每个局面里每手牌的数字。算一次约 5 分钟，存盘后重复使用。"""
    cache = DATA_DIR / "flop" / "features.npz"
    if cache.exists():
        with np.load(cache) as saved:
            if np.array_equal(saved["index"], data["index"]) and saved["static"].shape[2] == HAND_STATIC_DIM:
                return {key: saved[key] for key in saved.files}
    spots = len(data["index"])
    root = np.zeros(spots, dtype=np.int64)
    at_root = np.flatnonzero(data["node_path"] == "")
    root[data["node_spot"][at_root]] = at_root
    out = {"static": np.zeros((spots, 1326, HAND_STATIC_DIM), dtype=np.float16),
           "seat": np.zeros((spots, 2, 1326, HAND_DIM - HAND_STATIC_DIM), dtype=np.float32),
           "class_range": np.zeros((spots, 2, 169), dtype=np.float32),
           "range_equity": np.zeros((spots, 2), dtype=np.float32)}
    started = time.perf_counter()
    for spot in range(spots):
        # 翻牌开始时双方的范围：求解器实际用的那一份（去掉了权重太低的牌）
        weights = torch.tensor(data["node_reach"][root[spot]], device=device)
        features = hand_features(torch.tensor(data["board"][spot].astype(np.int64), device=device), weights)
        for key in out:
            out[key][spot] = features[key].cpu().numpy()
        if (spot + 1) % 500 == 0:
            print(f"  算输入：{spot + 1}/{spots} 个局面，已用 {time.perf_counter() - started:.0f} 秒")
    out["index"] = data["index"]
    np.savez(cache, **out)
    return out


def prepare(device: str, compact: bool) -> SimpleNamespace:
    """读数据、算输入，全部放到显卡上。"""
    data = load_raw()
    features = spot_features(data, device)

    def gpu(array: np.ndarray, kind=None) -> torch.Tensor:
        return torch.as_tensor(array if kind is None else array.astype(kind), device=device)

    d = SimpleNamespace()
    d.spots = len(data["index"])
    d.profile = data["profile"]
    d.usable = (data["profile"][:, 0] < 0) | (data["lock_gap"] <= MAX_LOCK_GAP)
    d.rival_seat = data["rival_seat"]
    spot = {"board": gpu(data["board"], np.int64), "pot": gpu(data["pot"]), "stack": gpu(data["stack"]),
            "rival_seat": gpu(data["rival_seat"], np.int64), "initiative": gpu(data["initiative"], np.int64),
            "profile": gpu(data["profile"]), "class_range": gpu(features["class_range"]),
            "range_equity": gpu(features["range_equity"]), "range_shape": range_shape(gpu(features["seat"]))}
    path_index = np.array([PATHS.index(str(path)) for path in data["node_path"]])
    node = {"spot": gpu(data["node_spot"], np.int64), "path": gpu(path_index), "player": gpu(data["node_player"], np.int64),
            "pot": gpu(data["node_pot"]), "put": gpu(data["node_put"]), "available": gpu(data["node_available"]),
            "bet_to": gpu(data["node_bet_to"]), "allin": gpu(data["node_allin"])}
    d.context = context_features(spot, node, compact)
    d.context_dim = d.context.shape[1]
    assert compact or d.context_dim == CONTEXT_DIM
    # 翻牌和翻牌开始时双方的范围：只在最后量用时的时候用（按实战的做法从头算一遍输入）
    d.board, d.pot = spot["board"], spot["pot"]
    root = np.zeros(d.spots, dtype=np.int64)
    at_root = np.flatnonzero(data["node_path"] == "")
    root[data["node_spot"][at_root]] = at_root
    d.root_weights = gpu(data["node_reach"][root])
    d.static, d.seat = gpu(features["static"]), gpu(features["seat"])
    d.node_spot, d.node_player, d.node_path = node["spot"], node["player"], node["path"]
    d.node_pot, d.available = node["pot"], node["available"]
    d.node_is_rival = d.node_player == spot["rival_seat"][d.node_spot]
    d.node_profiled = spot["profile"][d.node_spot, 0] >= 0
    d.fold_flop = spot["profile"][d.node_spot, PROFILE_FIELDS.index("fold_flop")]
    d.strategy = gpu(data["node_strategy"])  # float16
    players = data["node_player"].astype(np.int64)
    both = gpu(data["node_reach"])  # [决策点, 座位, 1326]
    reach = both[torch.arange(len(players), device=device), d.node_player]  # 行动方每手牌走到这里的可能性
    d.reach = reach
    # 一个决策点在实战里出现的可能性：双方各自把牌局带到这里的可能性相乘
    arrive = both.sum(2) / d.root_weights.sum(2)[d.node_spot]
    d.occurs = arrive[:, 0] * arrive[:, 1]
    # 对手按他的打法根本走不到的决策点（例如从不下注的对手下了注）：求解器在这里给的打法没有意义，不用
    rows = torch.arange(len(players), device=device)
    reachable = arrive[rows, 1 - d.node_player] > MIN_REACH
    evs = gpu(data["node_evs"])
    known = torch.isfinite(evs).all(2)
    d.evs = torch.nan_to_num(evs)
    d.unreachable = int((~reachable).sum())
    d.row_node, d.row_hand = torch.nonzero((reach > MIN_REACH) & known & reachable[:, None], as_tuple=True)
    # 一手牌越可能走到这个决策点、这个决策点越常出现，猜错罚得越重；很少见的也保留一些分量，不至于完全不学
    often = d.occurs.sqrt().clamp(0.1, 1.0)
    d.row_weight = (0.1 + 0.9 * reach[d.row_node, d.row_hand] / reach.amax(1)[d.row_node]) * often[d.row_node]
    return d


def inputs(d: SimpleNamespace, node: torch.Tensor, hand: torch.Tensor) -> torch.Tensor:
    spot = d.node_spot[node]
    return torch.cat([d.context[node], d.static[spot, hand].float(), d.seat[spot, d.node_player[node], hand]], dim=1)


@torch.no_grad()
def predict(model: FlopNet, d: SimpleNamespace, rows: torch.Tensor, blind: bool = False) -> torch.Tensor:
    """rows 这些数据上网络给出的频率。blind=True 时把对手统计那几列清零，相当于让网络不看对手。"""
    model.eval()
    parts = []
    for begin in range(0, len(rows), 131072):
        batch = rows[begin : begin + 131072]
        x = inputs(d, d.row_node[batch], d.row_hand[batch])
        if blind:
            x[:, profile_columns(d.context_dim)] = 0
        parts.append(model(x, d.available[d.row_node[batch]]).exp())
    return torch.cat(parts)


def per_node(d: SimpleNamespace, rows: torch.Tensor, values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """把每条数据上的数字按决策点取平均（按走到这里的可能性加权）。返回（每个决策点的平均值, 这些决策点的编号）。"""
    node = d.row_node[rows]
    weight = d.reach[node, d.row_hand[rows]]
    total = torch.zeros(len(d.node_spot), device=values.device).index_add_(0, node, weight)
    summed = torch.zeros(len(d.node_spot), device=values.device).index_add_(0, node, weight * values)
    nodes = torch.nonzero(total > 0).squeeze(1)
    return summed[nodes] / total[nodes], nodes


def played(frequencies: torch.Tensor) -> torch.Tensor:
    """实战时真正执行的频率：低于 3% 的动作当作不做（和 gtopen_strategy.py 里的 MIN_FREQUENCY 一致）。"""
    kept = torch.where(frequencies >= 0.03, frequencies, torch.zeros_like(frequencies))
    total = kept.sum(1, keepdim=True)
    return torch.where(total > 0, kept / total.clamp(min=1e-9), frequencies)


def measure(d: SimpleNamespace, rows: torch.Tensor, predicted: torch.Tensor) -> dict:
    """和求解器比，每个决策点一个数：频率差多少（百分点）、按这套频率打比按求解器的打少赢多少（bb）。

    weight 是这个决策点在实战里出现的可能性，汇总时按它加权：很少走到的决策点差得多一些影响不大。
    """
    node, hand = d.row_node[rows], d.row_hand[rows]
    answer = d.strategy[node, hand].float()
    answer = answer / answer.sum(1, keepdim=True).clamp(min=1e-6)
    distance, nodes = per_node(d, rows, (predicted - answer).abs().sum(1) / 2 * 100)
    lost, _ = per_node(d, rows, ((played(answer) - played(predicted)) * d.evs[node, hand]).sum(1))
    return {"nodes": nodes, "distance": distance, "lost": lost, "weight": d.occurs[nodes], "answer": answer}


def average(values: torch.Tensor, weight: torch.Tensor, keep: torch.Tensor | None = None) -> float:
    if keep is not None:
        values, weight = values[keep], weight[keep]
    return (values * weight).sum().item() / max(weight.sum().item(), 1e-12)


def train(d: SimpleNamespace, train_spots: np.ndarray, held_rows: torch.Tensor, args, device: str) -> FlopNet:
    in_train = torch.zeros(d.spots, dtype=torch.bool, device=device)
    in_train[torch.as_tensor(train_spots, device=device)] = True
    rows = torch.nonzero(in_train[d.node_spot[d.row_node]]).squeeze(1)
    model = FlopNet(d.context_dim + HAND_DIM, hidden=args.hidden, layers=args.layers, dropout=args.dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    # 局面少的时候也保证足够的更新次数，否则小数据的结果会因为“没练够”而偏差
    epochs = max(args.epochs, int(np.ceil(args.min_steps * args.batch / len(rows))))
    steps = epochs * int(np.ceil(len(rows) / args.batch))
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=args.lr, total_steps=steps, pct_start=0.1)
    print(f"训练：{len(train_spots)} 个局面，{len(rows)} 条数据，{epochs} 轮（{steps} 次更新）")
    started = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        order = rows[torch.randperm(len(rows), device=device)]
        total = weight_total = 0.0
        for begin in range(0, len(order), args.batch):
            batch = order[begin : begin + args.batch]
            node, hand = d.row_node[batch], d.row_hand[batch]
            answer = d.strategy[node, hand].float()
            answer = answer / answer.sum(1, keepdim=True).clamp(min=1e-6)
            weight = d.row_weight[batch]
            # 交叉熵：网络给求解器常选的动作的概率越高，损失越小
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                log_p = model(inputs(d, node, hand), d.available[node])
            log_p = log_p.float()
            loss = -(weight * (answer * log_p).sum(1)).sum() / weight.sum()
            if args.ev_weight > 0:
                # 再加一项：网络把多少频率放在了“比最好的动作少赢”的动作上，少赢得越多罚得越重（按当时底池的比例算）。
                # 只对争取多赢的一方算：看对手的局面里对手是按统计固定的，他的动作不是按收益选的
                legal = d.available[node]
                evs = d.evs[node, hand]
                best = evs.masked_fill(~legal, -1e9).amax(1, keepdim=True)
                worse = ((best - evs) * legal / d.node_pot[node][:, None]).clamp(0, 3)
                counts = ~(d.node_is_rival[node] & d.node_profiled[node])
                loss = loss + args.ev_weight * (weight * counts * (log_p.exp() * worse).sum(1)).sum() / weight.sum()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            schedule.step()
            total += loss.item() * weight.sum().item()
            weight_total += weight.sum().item()
        if epoch % max(1, epochs // 6) == 0 or epoch == epochs:
            m = measure(d, held_rows, predict(model, d, held_rows))
            print(f"  第 {epoch:3d} 轮  训练损失 {total / weight_total:.4f}  留出局面：频率差 "
                  f"{average(m['distance'], m['weight']):.1f} 个百分点，已用 {time.perf_counter() - started:.0f} 秒")
    return model


def report(d: SimpleNamespace, model: FlopNet, train_spots: np.ndarray, held_rows: torch.Tensor, device: str) -> dict:
    """留出局面上的详细对比。返回几项总的数字。"""
    predicted = predict(model, d, held_rows)
    m = measure(d, held_rows, predicted)
    nodes, answer = m["nodes"], m["answer"]
    blind = measure(d, held_rows, predict(model, d, held_rows, blind=True))

    # 对照：不看牌，只看走到了哪个决策点。用训练局面里同一个决策点的平均频率
    in_train = torch.zeros(d.spots, dtype=torch.bool, device=device)
    in_train[torch.as_tensor(train_spots, device=device)] = True
    train_rows = torch.nonzero(in_train[d.node_spot[d.row_node]]).squeeze(1)
    typical = torch.zeros(len(PATHS), 3, device=device)
    for begin in range(0, len(train_rows), 2_000_000):
        part = train_rows[begin : begin + 2_000_000]
        node, hand = d.row_node[part], d.row_hand[part]
        typical.index_add_(0, d.node_path[node], d.strategy[node, hand].float() * d.reach[node, hand][:, None])
    typical = typical / typical.sum(1, keepdim=True)
    held_node = d.row_node[held_rows]
    no_cards = typical[d.node_path[held_node]] * d.available[held_node]
    no_cards = measure(d, held_rows, no_cards / no_cards.sum(1, keepdim=True))

    hero, profiled = ~d.node_is_rival[nodes], d.node_profiled[nodes]
    occurs = m["weight"]
    pot_share = 100 / d.node_pot[nodes]  # 把 bb 换成“占当时底池的百分比”

    def line(label: str, keep: torch.Tensor) -> None:
        if not keep.any():
            return
        # “少赢多少”只对我方的决策点有意义：对手是按统计固定的，他的打法本来就不是在争取多赢
        mine = keep & hero
        lost = (f"{average(m['lost'] * pot_share, occurs, mine):6.2f}      "
                f"{average(no_cards['lost'] * pot_share, occurs, mine):6.2f}" if mine.any() else "     -           -")
        print(f"{label:<22}{int(keep.sum()):>6}    {average(m['distance'], occurs, keep):5.1f}      "
              f"{average(blind['distance'], occurs, keep):5.1f}      {average(no_cards['distance'], occurs, keep):5.1f}      {lost}")

    print("\n--- 留出局面上和求解器的对比（按每个决策点在实战里出现的可能性加权）---")
    print("频率差：0 是完全一样，100 是完全相反（百分点）。少赢：按这种打法代替求解器的打法，在这个决策点少赢多少（占当时底池的百分比）")
    print("                      决策点数  网络的频率差  不看对手  不看牌    网络少赢    不看牌少赢")
    line("全部", torch.ones_like(hero))
    line("看对手的局面，轮到我", profiled & hero)
    line("看对手的局面，轮到对手", profiled & ~hero)
    line("均衡的局面", ~profiled)
    for index, path in enumerate(PATHS):
        line(f"决策点 {path or '(开始)'}", d.node_path[nodes] == index)

    # 整个翻牌合起来：我方每个决策点的“少赢” × 这个决策点出现的可能性，加在一起，就是打一次翻牌平均少赢多少
    def per_flop(result: dict) -> tuple[float, float]:
        spot = d.node_spot[nodes]
        total = torch.zeros(d.spots, device=device).index_add_(0, spot[hero], (result["lost"] * occurs)[hero])
        held = torch.unique(spot)
        return total[held].mean().item(), (total[held] / d.pot[held]).mean().item() * 100

    flop_bb, flop_share = per_flop(m)
    base_bb, base_share = per_flop(no_cards)
    blind_bb, blind_share = per_flop(blind)

    # 对照：在训练时见过的局面上差多少。和留出局面差得远，说明网络是在“背”见过的局面，需要更多局面
    seen = torch.zeros(d.spots, dtype=torch.bool, device=device)
    seen[torch.as_tensor(train_spots[: len(torch.unique(d.node_spot[nodes]))], device=device)] = True
    seen_rows = torch.nonzero(seen[d.node_spot[d.row_node]]).squeeze(1)
    seen_m = measure(d, seen_rows, predict(model, d, seen_rows))
    seen_hero = ~d.node_is_rival[seen_m["nodes"]]
    seen_total = torch.zeros(d.spots, device=device).index_add_(
        0, d.node_spot[seen_m["nodes"]][seen_hero], (seen_m["lost"] * seen_m["weight"])[seen_hero])
    seen_spots = torch.nonzero(seen).squeeze(1)
    print(f"\n整个翻牌合起来：按网络打，平均每个翻牌比求解器少赢 {flop_bb:.3f} bb，是翻牌开始时底池的 {flop_share:.2f}%"
          f"（不看牌的对照：{base_bb:.3f} bb，{base_share:.2f}%；同一个网络不看对手：{blind_bb:.3f} bb，{blind_share:.2f}%）")
    spot_of = d.node_spot[nodes]
    each = torch.zeros(d.spots, device=device).index_add_(0, spot_of[hero], (m["lost"] * occurs)[hero])
    each = (each / d.pot)[torch.unique(spot_of)] * 100
    print(f"  按局面看（占翻牌开始时底池）：一半的局面少赢不到 {each.median().item():.2f}%，九成不到 "
          f"{each.quantile(0.9).item():.2f}%，最多 {each.max().item():.1f}%")
    print(f"  对照，同样多个训练时见过的局面：频率差 {average(seen_m['distance'], seen_m['weight']):.1f} 个百分点，"
          f"每个翻牌少赢 {seen_total[seen_spots].mean().item():.3f} bb"
          f"（{(seen_total[seen_spots] / d.pot[seen_spots]).mean().item() * 100:.2f}%）")

    # 下面两张表里每条数据的分量：这手牌在这个决策点里占的比重 × 这个决策点出现的可能性
    reach_row = d.reach[held_node, d.row_hand[held_rows]]
    node_total = torch.zeros(len(d.node_spot), device=device).index_add_(0, held_node, reach_row)
    weight = reach_row / node_total[held_node] * d.occurs[held_node]
    clear = answer.max(1).values >= 0.7
    same = (predicted.argmax(1) == answer.argmax(1)) & clear
    print(f"\n求解器有明确倾向时（某个动作不低于 70%，按可能性加权占 {(weight * clear).sum() / weight.sum():.0%}），"
          f"网络的首选动作和它一致 {(weight * same).sum() / (weight * clear).sum():.1%}")

    # 网络有没有学到“按对手调整”：没人下注、轮到我时，弱牌和强牌的下注频率，按对手的弃牌率分组
    equity = d.seat[d.node_spot[held_node], d.node_player[held_node], d.row_hand[held_rows], 1]
    unbet = (d.node_path[held_node] <= 1) & ~d.node_is_rival[held_node]
    fold = d.fold_flop[held_node]
    known = d.node_profiled[held_node]
    print("\n--- 没人下注、轮到我时的下注频率，按对手“面对下注的弃牌率”分 ---")
    print("                        弱牌（胜率低于 35%）      强牌（胜率高于 65%）")
    print("对手                    求解器    网络            求解器    网络")
    for label, group in (("均衡（不看对手）", ~known), ("弃牌率低于 25%", known & (fold < 25)),
                         ("弃牌率 25% 到 45%", known & (fold >= 25) & (fold < 45)), ("弃牌率高于 45%", known & (fold >= 45))):
        cells = []
        for strength in (equity < 0.35, equity > 0.65):
            keep = unbet & group & strength
            total = weight[keep].sum().clamp(min=1e-9)
            cells += [(weight[keep] * answer[keep, 2]).sum() / total, (weight[keep] * predicted[keep, 2]).sum() / total]
        print(f"{label:<18}  {cells[0]:6.0%}    {cells[1]:6.0%}          {cells[2]:6.0%}    {cells[3]:6.0%}")

    return {"distance": average(m["distance"], occurs), "blind": average(blind["distance"], occurs),
            "no_cards": average(no_cards["distance"], occurs), "flop_bb": flop_bb, "flop_share": flop_share,
            "base_bb": base_bb, "base_share": base_share}


@torch.no_grad()
def timing(d: SimpleNamespace, model: FlopNet, spot: int, device: str) -> None:
    """实战时翻牌要做的事：算一个局面里每手牌的数字，再把这个局面的全部决策点、全部 1326 手牌问一遍网络。"""
    data_board = d.board[spot]
    weights = d.root_weights[spot]
    nodes = torch.nonzero(d.node_spot == spot).squeeze(1)
    model.eval()
    seconds = []
    for _ in range(6):
        torch.cuda.synchronize() if device == "cuda" else None
        started = time.perf_counter()
        features = hand_features(data_board, weights)
        middle = time.perf_counter()
        node = nodes.repeat_interleave(1326)
        hand = torch.arange(1326, device=device).repeat(len(nodes))
        x = torch.cat([d.context[node], features["static"][hand], features["seat"][d.node_player[node], hand]], dim=1)
        model(x, d.available[node]).exp()
        torch.cuda.synchronize() if device == "cuda" else None
        seconds.append((middle - started, time.perf_counter() - middle))
    first, second = np.median(seconds[1:], axis=0)
    print(f"\n用时（一个局面，{len(nodes)} 个决策点 × 1326 手牌）：算牌力和胜率 {first:.3f} 秒，问网络 {second:.3f} 秒，"
          f"合计 {first + second:.3f} 秒")


def main() -> None:
    parser = argparse.ArgumentParser(description="训练翻牌的策略网络")
    parser.add_argument("--train-spots", type=int, nargs="+", default=[0],
                        help="用多少个局面训练；给几个数就依次各训练一次，0 表示全部")
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--min-steps", type=int, default=6000, help="局面少时也至少更新这么多次")
    parser.add_argument("--hidden", type=int, default=768)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--batch", type=int, default=16384)
    parser.add_argument("--lr", type=float, default=1e-3)
    # 下面三项是防止网络死记见过的局面（2026-12-13 比较过：不加时留出局面上的频率差是 15.6 个百分点，加了是 12.6）
    parser.add_argument("--dropout", type=float, default=0.3, help="训练时随机关掉多大比例的中间结果")
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--full-ranges", action="store_true",
                        help="双方的范围给全 169 种起手牌；默认只给简写（强中弱各多少）")
    parser.add_argument("--ev-weight", type=float, default=0.0,
                        help="训练时“少赢多少”那一项的分量；0 表示只学频率")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    started = time.perf_counter()
    d = prepare(device, not args.full_ranges)

    # 留出十分之一的局面完全不参与训练。按局面留出而不是按行留出：
    # 同一个局面里翻牌和范围相同，按行留出等于让网络提前见过这个局面。
    spots = np.flatnonzero(d.usable)
    np.random.default_rng(args.seed).shuffle(spots)
    held, rest = spots[: len(spots) // 10], spots[len(spots) // 10 :]
    in_held = torch.zeros(d.spots, dtype=torch.bool, device=device)
    in_held[torch.as_tensor(held, device=device)] = True
    held_rows = torch.nonzero(in_held[d.node_spot[d.row_node]]).squeeze(1)
    print(f"对手按他的打法走不到的决策点 {d.unreachable} 个，不用")
    print(f"设备 {device}；{d.spots} 个局面，其中 {int((~d.usable).sum())} 个统计没调到位不用；"
          f"留出 {len(held)} 个局面（{len(held_rows)} 条数据）；准备用了 {time.perf_counter() - started:.0f} 秒")
    print(f"输入 {d.context_dim + HAND_DIM} 个数字（局面 {d.context_dim} + 牌 {HAND_DIM}），输出 3 个动作的频率")

    results = []
    for count in args.train_spots:
        chosen = rest if count <= 0 else rest[:count]
        print(f"\n==================== 用 {len(chosen)} 个局面训练 ====================")
        model = train(d, chosen, held_rows, args, device)
        results.append((len(chosen), report(d, model, chosen, held_rows, device)))

    if len(results) > 1:
        print("\n--- 训练用的局面数 对 留出局面上的结果 ---")
        print("局面数   频率差（百分点）  每个翻牌少赢（bb）  占翻牌开始时底池")
        for count, r in results:
            print(f"{count:>6}   {r['distance']:8.1f}          {r['flop_bb']:8.3f}          {r['flop_share']:6.2f}%")
        last = results[-1][1]
        print(f"对照：不看牌只看决策点，频率差 {last['no_cards']:.1f}，每个翻牌少赢 {last['base_bb']:.3f} bb（{last['base_share']:.2f}%）")

    timing(d, model, int(held[0]), device)  # 拿留出的第一个局面量用时

    out = DATA_DIR / "models" / "flop_policy.pt"
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": model.state_dict(), "hidden": args.hidden, "layers": args.layers,
                "dropout": args.dropout, "compact": not args.full_ranges,
                "context_dim": d.context_dim, "hand_dim": HAND_DIM, "paths": list(PATHS),
                "train_spots": results[-1][0], "held_out": results[-1][1]}, out)
    print(f"\n模型已保存到 {out}")


if __name__ == "__main__":
    main()
