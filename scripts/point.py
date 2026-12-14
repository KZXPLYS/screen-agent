"""让模型按目标决定“点哪里”，换算成屏幕坐标，并在截图上画出标记。

只画标记，不会真的点击。用来在接入真实点击之前检查模型点得准不准。

运行方式（先 conda activate screen-agent）：
    python scripts/point.py default -g "点击播放按钮"
    python scripts/point.py poker -g "点击加注按钮"

注意：运行时区域里显示的内容会被发送给模型服务商，每次调用都会花钱。
"""

import argparse

from screen_agent.actions import Click, draw_marker, image_to_region, region_to_screen
from screen_agent.capture import grab
from screen_agent.cli import (
    call_or_exit,
    load_region_or_exit,
    require_api_key,
    save_shot,
    usage_line,
)
from screen_agent.models import ClaudeModel
from screen_agent.tasks import decide


def main() -> None:
    parser = argparse.ArgumentParser(description="让模型指出要点击的位置并在截图上标出来")
    parser.add_argument("name", nargs="?", default="default", help="区域的名字")
    parser.add_argument("-g", "--goal", required=True, help="目标，例如：点击加注按钮")
    args = parser.parse_args()

    region = load_region_or_exit(args.name)
    require_api_key()

    image = grab(region)
    shot_path = save_shot(image, args.name)
    print(f"截图已保存到  {shot_path}")

    model = ClaudeModel()
    decision = call_or_exit(lambda: decide(model, image, args.goal))
    action, reply = decision.action, decision.reply

    if isinstance(action, Click):
        rx, ry = image_to_region(action.x, action.y, reply.image_size, region)
        sx, sy = region_to_screen(rx, ry, region)
        marked_path = shot_path.with_name(f"{shot_path.stem}-marked.png")
        draw_marker(image, rx, ry).save(marked_path)

        print(f"模型的决定  点击：{action.reason}")
        print(f"图上坐标    ({action.x}, {action.y})，图片 {reply.image_size[0]}x{reply.image_size[1]}")
        print(f"区域内坐标  ({rx}, {ry})")
        print(f"屏幕坐标    ({sx}, {sy})")
        print(f"标记图已保存到  {marked_path}")
    else:
        print(f"模型的决定  不操作：{action.reason}")

    print(f"用量        {usage_line(reply)}")


if __name__ == "__main__":
    main()
