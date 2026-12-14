"""环境检查：确认 Python、依赖库和屏幕信息都正常。

运行方式（先 conda activate screen-agent）：
    python scripts/check_env.py
"""

import sys
from importlib.metadata import version

import mss

from screen_agent.capture.dpi import enable_dpi_awareness, system_scale


def main() -> None:
    enable_dpi_awareness()

    print(f"Python      {sys.version.split()[0]}")
    for name in ("mss", "pillow", "pywin32", "anthropic"):
        print(f"{name:<11} {version(name)}")

    print(f"显示缩放    {system_scale():.0%}")

    with mss.MSS() as sct:
        # monitors[0] 是所有显示器拼在一起的大画布，从 1 开始才是单个显示器
        for i, mon in enumerate(sct.monitors[1:], start=1):
            print(
                f"显示器 {i}    {mon['width']}x{mon['height']}"
                f"，左上角在 ({mon['left']}, {mon['top']})"
            )

    print("环境正常")


if __name__ == "__main__":
    main()
