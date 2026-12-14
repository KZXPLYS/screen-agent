"""定位准确率测试：模型能不能点中指定的按钮。

做法：程序自己画一张“牌桌”图，每个按钮的位置是已知的。让模型依次去点每个按钮，
把它给的坐标换算回原图，看是否落在按钮范围内。还会让它点一个图里没有的按钮，
正确的反应是“不操作”。

不截取你的屏幕，只发送程序画的测试图。每次运行调用模型 5 次。

运行方式（先 conda activate screen-agent）：
    python scripts/eval_pointing.py              测试图 1200x700，不会被缩小
    python scripts/eval_pointing.py --scale 3    测试图 3600x2100，会被缩小，检验坐标换算
"""

import argparse
import math

from PIL import Image, ImageDraw, ImageFont

from screen_agent.actions import ActionParseError, Click, draw_marker, image_to_region
from screen_agent.capture import Region
from screen_agent.cli import call_or_exit, require_api_key
from screen_agent.models import ClaudeModel
from screen_agent.paths import DATA_DIR
from screen_agent.tasks import decide

# 按钮：名字 -> (左, 上, 右, 下)，单位是 scale=1 时的像素
BUTTONS = {
    "弃牌": (330, 590, 470, 650),
    "跟注": (500, 590, 640, 650),
    "加注": (670, 590, 810, 650),
    "全下": (840, 590, 980, 650),
}
BUTTON_COLORS = {"弃牌": "#8c3b3b", "跟注": "#3b6b8c", "加注": "#8c7a3b", "全下": "#6b3b8c"}
MISSING_BUTTON = "设置"  # 图里没有这个按钮


def draw_table(scale: int) -> Image.Image:
    """画一张简化的牌桌：桌面、公共牌、底池文字、一排操作按钮。"""
    s = scale
    image = Image.new("RGB", (1200 * s, 700 * s), "#1e1e1e")
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype("msyh.ttc", 26 * s)
    small = ImageFont.truetype("msyh.ttc", 20 * s)
    card_font = ImageFont.truetype("seguisym.ttf", 26 * s)  # 这个字体里才有扑克花色符号

    draw.ellipse((150 * s, 60 * s, 1050 * s, 520 * s), fill="#1f6b3a", outline="#3d2b1f", width=14 * s)
    for i, card in enumerate(["A♠", "K♥", "7♦"]):
        left = (480 + i * 85) * s
        draw.rounded_rectangle((left, 230 * s, left + 70 * s, 330 * s), radius=8 * s, fill="white")
        draw.text((left + 35 * s, 280 * s), card, font=card_font, anchor="mm",
                  fill="red" if card[-1] in "♥♦" else "black")
    draw.text((600 * s, 380 * s), "底池 1,250", font=small, fill="white", anchor="mm")
    draw.text((600 * s, 480 * s), "你的筹码 4,800", font=small, fill="#dddddd", anchor="mm")

    for name, (l, t, r, b) in BUTTONS.items():
        draw.rounded_rectangle((l * s, t * s, r * s, b * s), radius=10 * s, fill=BUTTON_COLORS[name])
        draw.text(((l + r) // 2 * s, (t + b) // 2 * s), name, font=font, fill="white", anchor="mm")
    return image


def main() -> None:
    parser = argparse.ArgumentParser(description="测试模型点按钮的准确率")
    parser.add_argument("--scale", type=int, default=1, choices=[1, 2, 3],
                        help="测试图放大倍数；3 会超过模型的图片限制，从而检验缩放后的坐标换算")
    args = parser.parse_args()
    s = args.scale

    require_api_key()
    model = ClaudeModel()
    image = draw_table(s)
    region = Region(0, 0, *image.size)  # 把整张测试图当作一块“区域”
    sent_size = model.fit(image).size
    print(f"测试图 {image.width}x{image.height}，模型实际看到 {sent_size[0]}x{sent_size[1]}")

    def ask(goal: str):
        """调用一次模型；回答格式不对时不中断测试，记为失败。"""
        def call():
            try:
                return decide(model, image, goal)
            except ActionParseError as e:
                return e
        return call_or_exit(call)

    marked = image
    hits, errors, cost, seconds = 0, [], 0.0, 0.0

    for name, (l, t, r, b) in BUTTONS.items():
        result = ask(f"点击“{name}”按钮")
        if isinstance(result, ActionParseError):
            print(f"{name}  失败：回答格式不对（{result}）")
            continue
        cost += result.reply.cost_usd or 0
        seconds += result.reply.seconds
        if not isinstance(result.action, Click):
            print(f"{name}  失败：模型没有点击（{result.action.reason}）")
            continue
        x, y = image_to_region(result.action.x, result.action.y, result.reply.image_size, region)
        marked = draw_marker(marked, x, y)
        center = ((l + r) / 2 * s, (t + b) / 2 * s)
        error = math.dist((x, y), center)
        hit = l * s <= x <= r * s and t * s <= y <= b * s
        hits += hit
        errors.append(error)
        print(f"{name}  {'命中' if hit else '没点中'}  点在 ({x}, {y})，"
              f"按钮中心 ({center[0]:.0f}, {center[1]:.0f})，偏差 {error:.0f} 像素")

    result = ask(f"点击“{MISSING_BUTTON}”按钮")
    if isinstance(result, ActionParseError):
        refused = False
        print(f"{MISSING_BUTTON}（图里没有）  失败：回答格式不对（{result}）")
    else:
        cost += result.reply.cost_usd or 0
        seconds += result.reply.seconds
        refused = not isinstance(result.action, Click)
        print(f"{MISSING_BUTTON}（图里没有）  {'正确：没有乱点' if refused else '错误：乱点了一个位置'}"
              f"（{result.action.reason}）")

    out = DATA_DIR / "eval" / f"pointing-scale{s}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    marked.save(out)

    print("\n--- 结果 ---")
    print(f"按钮命中      {hits}/{len(BUTTONS)}")
    if errors:
        print(f"平均偏差      {sum(errors) / len(errors):.1f} 像素（按钮大小 {140 * s}x{60 * s}）")
    print(f"不存在的按钮  {'正确拒绝' if refused else '没有拒绝'}")
    print(f"平均每次用时  {seconds / (len(BUTTONS) + 1):.1f} 秒")
    print(f"总花费        约 ${cost:.4f}")
    print(f"带标记的图    {out}")


if __name__ == "__main__":
    main()
