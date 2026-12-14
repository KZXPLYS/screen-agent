"""训练翻牌前的策略网络，并在测试集上和求解器的答案对比。

数据是 PokerBench 的翻牌前部分（6 人桌、100 个大盲），每个局面带求解器给出的最优动作。

运行方式（先 conda activate screen-agent）：
    python -I scripts/train_preflop.py
    python -I scripts/train_preflop.py --epochs 100 --hidden 512

加 -I 是因为脚本会读取下载来的数据文件，隔离模式下 Python 不会从当前文件夹加载别的代码。

结果：
    data/models/preflop_policy.pt   训练好的模型
"""

import argparse
import random
import time
from collections import Counter, defaultdict

import torch
from torch import nn

from screen_agent.paths import DATA_DIR
from screen_agent.tasks.poker.learn.features import KINDS, PREFLOP_FEATURES, encode_preflop, legal_kinds
from screen_agent.tasks.poker.learn.model import PolicyNet
from screen_agent.tasks.poker.learn.pokerbench import Example, load_preflop
from screen_agent.tasks.poker.strategies import Baseline

TRAIN_FILE = DATA_DIR / "pokerbench" / "preflop_60k_train_set_game_scenario_information.csv"
TEST_FILE = DATA_DIR / "pokerbench" / "preflop_1k_test_set_game_scenario_information.csv"


def to_tensors(examples: list[Example], sizes: list[float], device: str):
    """把一批样本变成张量：输入、哪些动作合规、答案的类别、答案的加注档位（不是加注时为 -1）。"""
    x = torch.tensor([encode_preflop(e.spot) for e in examples], dtype=torch.float32, device=device)
    legal = torch.tensor([legal_kinds(e.spot) for e in examples], dtype=torch.bool, device=device)
    kind = torch.tensor([KINDS.index(e.kind) for e in examples], device=device)
    size = torch.tensor(
        [min(range(len(sizes)), key=lambda i: abs(sizes[i] - e.raise_to_bb)) if e.kind == "raise" else -1
         for e in examples],
        device=device,
    )
    return x, legal, kind, size


@torch.no_grad()
def predict(model: PolicyNet, x, legal):
    model.eval()
    kind_logits, size_logits = model(x, legal)
    return kind_logits.argmax(1), size_logits.argmax(1)


def score(pred_kind, pred_size, kind, size) -> tuple[float, float]:
    """(动作类别正确的比例, 类别和加注额都正确的比例)。"""
    right_kind = pred_kind == kind
    exact = right_kind & ((kind != KINDS.index("raise")) | (pred_size == size))
    return right_kind.float().mean().item(), exact.float().mean().item()


def main() -> None:
    parser = argparse.ArgumentParser(description="训练翻牌前的策略网络")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    train_all, test = load_preflop(TRAIN_FILE), load_preflop(TEST_FILE)

    # 数据里有些行的答案按规则做不了（例如能免费过牌却标了弃牌），这些行不参与训练和测试
    def usable(e: Example) -> bool:
        return legal_kinds(e.spot)[KINDS.index(e.kind)]

    dropped = sum(not usable(e) for e in train_all), sum(not usable(e) for e in test)
    train_all, test = [e for e in train_all if usable(e)], [e for e in test if usable(e)]
    sizes = sorted({e.raise_to_bb for e in train_all if e.kind == "raise"})

    # 留出十分之一的“局面 + 起手牌”组合不参与训练，用来在训练过程中观察模型有没有学到规律。
    # 按组合留出而不是按行留出：同一个组合在数据里会重复出现，按行留出等于让模型提前看到答案。
    keys = sorted({e.key for e in train_all})
    random.shuffle(keys)
    held_out = set(keys[: len(keys) // 10])
    train = [e for e in train_all if e.key not in held_out]
    valid = [e for e in train_all if e.key in held_out]

    print(f"设备 {device}" + (f"（{torch.cuda.get_device_name(0)}）" if device == "cuda" else ""))
    print(f"训练 {len(train)} 条，验证 {len(valid)} 条，测试 {len(test)} 条；"
          f"因答案不合规而剔除：训练集 {dropped[0]} 条，测试集 {dropped[1]} 条")
    print(f"输入 {len(PREFLOP_FEATURES)} 个数字，加注额 {len(sizes)} 档")

    tx, tlegal, tkind, tsize = to_tensors(train, sizes, device)
    vx, vlegal, vkind, vsize = to_tensors(valid, sizes, device)
    sx, slegal, skind, ssize = to_tensors(test, sizes, device)

    model = PolicyNet(len(PREFLOP_FEATURES), len(sizes), hidden=args.hidden).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    steps = args.epochs * math_ceil(len(train), 1024)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=2e-3, total_steps=steps)
    loss_fn = nn.CrossEntropyLoss()
    raise_index = KINDS.index("raise")

    start = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = torch.randperm(len(train), device=device)
        total = 0.0
        for begin in range(0, len(train), 1024):
            batch = order[begin : begin + 1024]
            kind_logits, size_logits = model(tx[batch], tlegal[batch])
            loss = loss_fn(kind_logits, tkind[batch])
            is_raise = tkind[batch] == raise_index
            if is_raise.any():  # 加注额只在答案是加注的样本上学
                loss = loss + loss_fn(size_logits[is_raise], tsize[batch][is_raise])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
            total += loss.item() * len(batch)
        if epoch % 10 == 0 or epoch == args.epochs:
            acc, exact = score(*predict(model, vx, vlegal), vkind, vsize)
            print(f"第 {epoch:3d} 轮  训练损失 {total / len(train):.4f}  验证集：动作类别 {acc:.1%}，完全一致 {exact:.1%}")
    print(f"训练用时 {time.perf_counter() - start:.1f} 秒\n")

    # ---------- 在测试集上和求解器的答案对比 ----------
    pred_kind, pred_size = predict(model, sx, slegal)
    acc, exact = score(pred_kind, pred_size, skind, ssize)

    train_keys = {e.key for e in train_all}
    seen = torch.tensor([e.key in train_keys for e in test], device=device)

    print("--- 测试集结果（和求解器答案一致的比例）---")
    print(f"训练出的网络   动作类别 {acc:.1%}   类别和加注额都一致 {exact:.1%}")
    for label, mask in (("训练时见过的组合", seen), ("训练时没见过的组合", ~seen)):
        if mask.any():
            a, x = score(pred_kind[mask], pred_size[mask], skind[mask], ssize[mask])
            print(f"   其中{label}（{int(mask.sum())} 条）  动作类别 {a:.1%}   都一致 {x:.1%}")
    print("   按答案的类别分：" + "，".join(
        f"{name} {(pred_kind[skind == i] == i).float().mean().item():.0%}"
        for i, name in enumerate(KINDS) if (skind == i).any()))

    # 对照一：项目里现有的规则基线（查起手牌表）
    rule = Baseline()
    rule_right = sum(rule.decide(e.spot).kind == e.kind for e in test) / len(test)
    print(f"规则基线       动作类别 {rule_right:.1%}")

    # 对照二：死记硬背。训练集里见过一模一样的组合就照抄，没见过就用这个局面里最常见的答案
    by_key, by_situation = defaultdict(Counter), defaultdict(Counter)
    for e in train_all:
        by_key[e.key][e.kind] += 1
        by_situation[e.key[:2]][e.kind] += 1
    overall = Counter(e.kind for e in train_all).most_common(1)[0][0]

    def memorized(e: Example) -> str:
        for table, key in ((by_key, e.key), (by_situation, e.key[:2])):
            if key in table:
                return table[key].most_common(1)[0][0]
        return overall

    print(f"死记硬背       动作类别 {sum(memorized(e) == e.kind for e in test) / len(test):.1%}")

    out = DATA_DIR / "models" / "preflop_policy.pt"
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": model.state_dict(), "sizes": sizes, "hidden": args.hidden,
                "features": PREFLOP_FEATURES, "kinds": KINDS}, out)
    print(f"\n模型已保存到 {out}")


def math_ceil(total: int, batch: int) -> int:
    return (total + batch - 1) // batch


if __name__ == "__main__":
    main()
