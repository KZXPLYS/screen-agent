"""训练河牌的策略网络，并在没参与训练的局面上和求解器的答案对比。

数据来自 scripts/gen_river_data.py：每条数据是“某手牌在某个决策点”的编码，
答案是各动作的频率。不了解对手时，答案是求解器的均衡打法；了解对手的倾向时，
答案偏向“针对这种对手的最优应对”，偏离越大偏得越多。

运行方式（先 conda activate screen-agent）：
    python scripts/train_river.py
    python scripts/train_river.py --epochs 60 --hidden 768

结果：
    data/models/river_policy.pt   训练好的模型
"""

import argparse
import time

import numpy as np
import torch

from screen_agent.paths import DATA_DIR
from screen_agent.tasks.poker.learn.model import RiverNet
from screen_agent.tasks.poker.learn.river_data import ACTIONS, RIVER_FEATURES


def load(seeds: list[int]):
    """读取一个或多个种子生成的数据，合在一起。不同种子的局面编号会错开。

    返回（输入, 答案, 合规动作, 局面编号, 均衡打法下两项倾向的平均值）。
    """
    parts, references = [], []
    for offset, seed in enumerate(seeds):
        path = DATA_DIR / "river" / f"river-exploit-seed{seed}.npz"
        with np.load(path) as data:
            if list(data["features"]) != list(RIVER_FEATURES) or list(data["actions"]) != ACTIONS:
                raise ValueError(f"{path.name} 是用旧的输入格式生成的，需要重新生成")
            parts.append((data["x"], data["y"], data["mask"], data["spot"].astype(np.int64) + offset * 10_000_000))
            references.append(data["reference"])
    return (*(np.concatenate(group) for group in zip(*parts)), np.mean(references, axis=0))


def total_variation(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """两个频率分布差多少：0 表示完全一样，1 表示完全不同。"""
    return (p - q).abs().sum(1) / 2


def main() -> None:
    parser = argparse.ArgumentParser(description="训练河牌的策略网络")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0], help="用哪些种子生成的数据（默认 0）")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--hidden", type=int, default=512)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    x, y, mask, spot, reference = load(args.seeds)

    # 留出十分之一的局面完全不参与训练。按局面留出而不是按行留出：
    # 同一个局面里的牌面和范围相同，按行留出等于让模型提前见过这个局面。
    spots = np.unique(spot)
    np.random.default_rng(args.seed).shuffle(spots)
    held_out = np.isin(spot, spots[: len(spots) // 10])

    def tensors(rows):
        return (torch.tensor(x[rows], device=device), torch.tensor(y[rows], device=device),
                torch.tensor(mask[rows], device=device))

    tx, ty, tm = tensors(~held_out)
    vx, vy, vm = tensors(held_out)
    print(f"设备 {device}；{len(spots)} 个局面，训练 {len(tx)} 条，留出 {len(vx)} 条（{len(spots) // 10} 个局面）")
    print(f"输入 {x.shape[1]} 个数字，输出 {len(ACTIONS)} 个动作的频率")

    model = RiverNet(x.shape[1], len(ACTIONS), hidden=args.hidden).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    batch_size = 4096
    steps = args.epochs * ((len(tx) + batch_size - 1) // batch_size)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=2e-3, total_steps=steps)

    @torch.no_grad()
    def evaluate(inputs, legal) -> torch.Tensor:
        model.eval()
        return torch.cat([model(inputs[i : i + 65536], legal[i : i + 65536]).exp() for i in range(0, len(inputs), 65536)])

    start = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = torch.randperm(len(tx), device=device)
        total = 0.0
        for begin in range(0, len(tx), batch_size):
            batch = order[begin : begin + batch_size]
            # 交叉熵：模型给求解器常选的动作的概率越高，损失越小
            loss = -(ty[batch] * model(tx[batch], tm[batch])).sum(1).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
            total += loss.item() * len(batch)
        if epoch % 10 == 0 or epoch == args.epochs:
            distance = total_variation(evaluate(vx, vm), vy).mean().item()
            print(f"第 {epoch:3d} 轮  训练损失 {total / len(tx):.4f}  留出局面上与求解器的平均差距 {distance:.3f}")
    print(f"训练用时 {time.perf_counter() - start:.0f} 秒\n")

    # ---------- 在留出的局面上评测 ----------
    column = list(RIVER_FEATURES).index
    predicted = evaluate(vx, vm)
    known = vx[:, column("有对手统计")] == 1

    # 把三项对手输入清零，相当于让模型“不看对手”，用来检验这些输入到底有没有起作用
    blind_x = vx.clone()
    blind_x[:, -3:] = 0
    ignoring = evaluate(blind_x, vm)

    # 对照：只看处在哪种决策点，不看手里的牌。用训练集里同一种决策点的平均频率
    codes = 2.0 ** torch.arange(len(ACTIONS), device=device)
    train_kinds, held_kinds = tm.float() @ codes, vm.float() @ codes
    no_cards = torch.zeros_like(vy)
    for kind in train_kinds.unique():
        no_cards[held_kinds == kind] = ty[train_kinds == kind].mean(0)

    def gap(prediction: torch.Tensor, rows: torch.Tensor) -> str:
        return f"{total_variation(prediction[rows], vy[rows]).mean().item():.3f}"

    print("--- 留出局面上的结果：与正确答案的平均差距（0 完全一样，1 完全不同）---")
    print(f"                      不了解对手（{int((~known).sum())} 条）   了解对手倾向（{int(known.sum())} 条）")
    print(f"训练出的网络          {gap(predicted, ~known)}                  {gap(predicted, known)}")
    print(f"同一个网络但不看对手  {gap(ignoring, ~known)}                  {gap(ignoring, known)}")
    print(f"只看决策点、不看牌    {gap(no_cards, ~known)}                  {gap(no_cards, known)}")

    clear = vy.max(1).values >= 0.7
    same = (predicted.argmax(1) == vy.argmax(1))[clear].float().mean().item()
    print(f"\n答案有明确倾向时（某个动作不低于 70%，占 {clear.float().mean().item():.0%}），网络的首选动作一致 {same:.1%}")

    # 模型有没有学到“按对手调整”：同样的牌，对手倾向不同，打法应该不同
    equity = vx[:, column("摊牌胜率")]
    fold_bias, aggression_bias = vx[:, column("对手弃牌偏差")], vx[:, column("对手攻击偏差")]
    unbet = vx[:, column("本街加注次数=0")] == 1
    facing = vx[:, column("跟注赔率")] > 0
    bets = [ACTIONS.index("bet_small"), ACTIONS.index("bet_big")]

    def groups(bias: torch.Tensor):
        return (("明显偏低", known & (bias < -0.25)), ("接近均衡或不了解", ~known | (bias.abs() < 0.1)),
                ("明显偏高", known & (bias > 0.25)))

    print("\n--- 最弱的牌（摊牌胜率低于 20%）没人下注时拿来诈唬的频率，按对手的弃牌倾向分 ---")
    print("对手面对下注的弃牌率    正确答案    网络")
    for label, rows in groups(fold_bias):
        rows = rows & unbet & (equity < 0.2)
        if rows.any():
            print(f"{label:<14}      {vy[rows][:, bets].sum(1).mean().item():6.0%}    {predicted[rows][:, bets].sum(1).mean().item():6.0%}")

    print("\n--- 中等牌力（摊牌胜率 40% 到 70%）面对下注时弃牌的频率，按对手的攻击倾向分 ---")
    print("对手的下注加注频率      正确答案    网络")
    fold = ACTIONS.index("fold")
    for label, rows in groups(aggression_bias):
        rows = rows & facing & (equity >= 0.4) & (equity < 0.7)
        if rows.any():
            print(f"{label:<14}      {vy[rows][:, fold].mean().item():6.0%}    {predicted[rows][:, fold].mean().item():6.0%}")

    print("\n--- 中上牌力（摊牌胜率 60% 到 80%）没人下注时下注拿价值的频率，按对手的弃牌倾向分 ---")
    print("对手面对下注的弃牌率    正确答案    网络")
    for label, rows in groups(fold_bias):
        rows = rows & unbet & (equity >= 0.6) & (equity < 0.8)
        if rows.any():
            print(f"{label:<14}      {vy[rows][:, bets].sum(1).mean().item():6.0%}    {predicted[rows][:, bets].sum(1).mean().item():6.0%}")

    out = DATA_DIR / "models" / "river_policy.pt"
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": model.state_dict(), "hidden": args.hidden, "features": list(RIVER_FEATURES),
                "actions": ACTIONS, "reference": [float(v) for v in reference]}, out)
    print(f"\n模型已保存到 {out}")


if __name__ == "__main__":
    main()
