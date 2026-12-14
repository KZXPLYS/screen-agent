"""截取一块已保存的区域，发给模型，打印模型的回答和这次调用的开销。

运行方式（先 conda activate screen-agent）：
    python scripts/ask_model.py                         用 default 区域和默认问题
    python scripts/ask_model.py poker                   用 poker 区域
    python scripts/ask_model.py poker -p "桌上有几张公共牌？"

注意：运行时区域里显示的内容会被发送给模型服务商，每次调用都会花钱。
"""

import argparse

from screen_agent.capture import grab
from screen_agent.cli import (
    call_or_exit,
    load_region_or_exit,
    require_api_key,
    save_shot,
    usage_line,
)
from screen_agent.models import ClaudeModel
from screen_agent.models.image import visual_tokens

DEFAULT_PROMPT = "用中文简要描述这张截图里有什么。"


def main() -> None:
    parser = argparse.ArgumentParser(description="截取一块区域并让模型看图回答")
    parser.add_argument("name", nargs="?", default="default", help="区域的名字")
    parser.add_argument("-p", "--prompt", default=DEFAULT_PROMPT, help="问模型的问题")
    args = parser.parse_args()

    region = load_region_or_exit(args.name)
    require_api_key()

    image = grab(region)
    print(f"截图已保存到  {save_shot(image, args.name)}")

    model = ClaudeModel()
    reply = call_or_exit(lambda: model.ask(image, args.prompt))

    width, height = reply.image_size
    print(f"发给模型的图片  {width}x{height}，约 {visual_tokens(width, height)} 个图片 token")
    print("\n--- 模型回答 ---")
    print(reply.text)
    print("\n--- 用量 ---")
    print(usage_line(reply))


if __name__ == "__main__":
    main()
