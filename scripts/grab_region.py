"""只截图，不调用模型：把一块已保存的区域截下来存到本地，用来攒测试用的截图。

不会发送任何内容，也不花钱。

运行方式（先 conda activate screen-agent）：
    python scripts/grab_region.py poker              截一张
    python scripts/grab_region.py poker -n 20 -i 3   每 3 秒截一张，共 20 张（Ctrl+C 可提前停止）

截图保存在 data/shots/<名字>/ 下，文件名是截图时间。
"""

import argparse
import time

from screen_agent.capture import grab
from screen_agent.cli import load_region_or_exit, save_shot


def main() -> None:
    parser = argparse.ArgumentParser(description="截取一块已保存的区域并存到本地")
    parser.add_argument("name", nargs="?", default="default", help="区域的名字")
    parser.add_argument("-n", "--count", type=int, default=1, help="一共截几张（默认 1）")
    parser.add_argument("-i", "--interval", type=float, default=3.0, help="两张之间隔几秒（默认 3）")
    args = parser.parse_args()
    if args.count < 1 or args.interval < 0:
        parser.error("张数至少为 1，间隔不能为负数")

    region = load_region_or_exit(args.name)

    try:
        for i in range(args.count):
            if i:
                time.sleep(args.interval)
            path = save_shot(grab(region), args.name)
            print(f"[{i + 1}/{args.count}] {path}")
    except KeyboardInterrupt:
        print("已停止")


if __name__ == "__main__":
    main()
