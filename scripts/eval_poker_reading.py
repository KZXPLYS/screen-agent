"""读牌准确率测试：模型能不能从牌桌图里读对底牌、底池、筹码、位置等信息。

做法：程序随机画一批牌桌图，每张图的正确答案是已知的。让模型逐张去读，
本地根据它读出的事实算出牌桌状态，再和正确答案逐项比较。

不截取你的屏幕，只发送程序画的测试图。每张图调用模型 1 次。

运行方式（先 conda activate screen-agent）：
    python scripts/eval_poker_reading.py                             12 张图，用最便宜的 Haiku 5.5
    python scripts/eval_poker_reading.py -n 100                      100 张图
    python scripts/eval_poker_reading.py --model claude-sonnet-5-5   换一个模型，同样的图
    python scripts/eval_poker_reading.py --effort medium             让模型多想一会儿

同一个 --seed 生成的图完全相同，所以不同模型、不同设置的结果可以直接对比。

结果文件（都在 data/eval/poker_reading/ 下）：
    seed<种子>-<序号>.png        测试图
    results-seed<种子>.jsonl     每张图一行：正确答案、模型读出的状态、读错的项
"""

import argparse
import json
import random
from dataclasses import asdict

from screen_agent.cli import call_or_exit, require_api_key
from screen_agent.models import ClaudeModel
from screen_agent.paths import DATA_DIR
from screen_agent.tasks.poker import ReadingError, TableState, derive, read_table
from screen_agent.tasks.poker.synthetic import draw_table, random_table


def same_number(a: float | None, b: float | None) -> bool:
    if a is None or b is None:
        return a is b
    return abs(a - b) < 0.06


def compare(state: TableState, truth: TableState) -> dict[str, tuple[bool, object, object]]:
    """逐项比较，返回 {项目: (是否正确, 模型读到的, 正确答案)}。"""
    mine, real = state.opponents, truth.opponents
    same_count = len(mine) == len(real)
    items = {
        "有没有牌": (state.in_hand, truth.in_hand),
        "底牌": (sorted(state.hero_cards), sorted(truth.hero_cards)),
        "位置": (state.position, truth.position),
        "人数": (state.players, truth.players),
        "后手 BB": (state.stack_bb, truth.stack_bb),
        "底池": (state.pot_bb, truth.pot_bb),
        "阶段": (state.street, truth.street),
        "公共牌": (list(state.board), list(truth.board)),
        "对手名字": ([o.name for o in mine], [o.name for o in real]),
        "对手位置": ([o.position for o in mine], [o.position for o in real]),
        "对手 BB": ([o.stack_bb for o in mine], [o.stack_bb for o in real]),
        "对手弃牌": ([o.folded for o in mine], [o.folded for o in real]),
    }
    result = {}
    for field, (got, want) in items.items():
        if field in ("后手 BB", "底池"):
            ok = same_number(got, want)
        elif field == "对手 BB":
            ok = same_count and all(same_number(a, b) for a, b in zip(got, want))
        else:
            ok = got == want
        result[field] = (ok, got, want)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="测试模型读牌的准确率")
    parser.add_argument("-n", "--count", type=int, default=12, help="测试图的张数（默认 12）")
    parser.add_argument("--seed", type=int, default=0, help="随机种子（默认 0）")
    parser.add_argument("--model", default="claude-haiku-5-5", help="模型（默认 claude-haiku-5-5）")
    parser.add_argument("--effort", default="low", choices=["low", "medium", "high"],
                        help="模型思考的多少（默认 low）")
    args = parser.parse_args()

    require_api_key()
    model = ClaudeModel(model=args.model, effort=args.effort)
    out_dir = DATA_DIR / "eval" / "poker_reading"
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / f"results-seed{args.seed}.jsonl"

    rng = random.Random(args.seed)
    correct: dict[str, int] = {}
    all_correct = unreadable = replies = 0
    cost = seconds = 0.0
    example: tuple[int, dict] | None = None

    print(f"模型 {args.model}，思考强度 {args.effort}，{args.count} 张图，种子 {args.seed}\n")

    with results_path.open("w", encoding="utf-8") as results:
        for index in range(1, args.count + 1):
            spec = random_table(rng)
            truth = spec.truth()
            image = draw_table(spec)
            image_name = f"seed{args.seed}-{index:02d}.png"
            image.save(out_dir / image_name)

            def call():
                """调用一次模型；读数格式不对或自相矛盾时不中断测试，记为读不出。"""
                try:
                    return read_table(model, image)
                except ReadingError as e:
                    return e

            result = call_or_exit(call)
            record = {"image": image_name, "truth": asdict(truth)}

            if isinstance(result, ReadingError):
                unreadable += 1
                record |= {"model": None, "error": str(result)}
                print(f"#{index:02d} 读不出：{result}")
            else:
                reading, reply = result
                replies += 1
                cost += reply.cost_usd or 0
                seconds += reply.seconds
                state = derive(reading)
                checks = compare(state, truth)
                for field, (ok, _, _) in checks.items():
                    correct[field] = correct.get(field, 0) + ok
                wrong = {field: (got, want) for field, (ok, got, want) in checks.items() if not ok}
                all_correct += not wrong
                record |= {"model": asdict(state), "wrong": list(wrong)}
                if example is None and state.in_hand and not wrong:
                    example = (index, state.to_dict())

                if wrong:
                    print(f"#{index:02d} 读错 {len(wrong)} 项")
                    for field, (got, want) in wrong.items():
                        print(f"     {field}：模型读成 {got}，应为 {want}")
                else:
                    print(f"#{index:02d} 全对    {truth.describe()}")

            results.write(json.dumps(record, ensure_ascii=False) + "\n")

    print("\n--- 各项准确率（读不出的图算错）---")
    for field, count in correct.items():
        print(f"{field}\t{count}/{args.count}")
    print(f"\n整张图全部读对  {all_correct}/{args.count}")
    print(f"读不出的图      {unreadable}/{args.count}")
    if replies:
        print(f"平均每张用时    {seconds / replies:.1f} 秒")
        print(f"平均每张花费    约 ${cost / replies:.5f}")
    print(f"总花费          约 ${cost:.4f}")
    print(f"测试图和结果    {out_dir}")
    print(f"每张图的返回    {results_path}")

    if example:
        index, params = example
        print(f"\n--- 返回参数示例（第 {index} 张图，这就是之后交给决策层的内容）---")
        print(json.dumps(params, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
