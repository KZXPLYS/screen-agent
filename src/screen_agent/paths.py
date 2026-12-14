"""运行时文件放在哪：选中的区域、截图。

    data/regions/<名字>.json        一个名字对应一块区域，重新框选同名区域才会替换
    data/shots/<名字>/<时间>.png    每次截图一个新文件，永远不覆盖旧的
"""

import re
from datetime import datetime
from pathlib import Path

# 本文件在 <项目>/src/screen_agent/ 下，往上两层就是项目文件夹
PROJECT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_DIR / "data"
REGIONS_DIR = DATA_DIR / "regions"
SHOTS_DIR = DATA_DIR / "shots"

# 名字会被用作文件名，所以只允许文字、数字、下划线和连字符
_NAME = re.compile(r"[\w-]+")


def check_name(name: str) -> str:
    if not _NAME.fullmatch(name):
        raise ValueError(f"区域名字只能包含文字、数字、下划线和连字符：{name!r}")
    return name


def region_path(name: str) -> Path:
    """名为 name 的区域存在哪个文件里。"""
    return REGIONS_DIR / f"{check_name(name)}.json"


def new_shot_path(name: str) -> Path:
    """给 name 区域的一张新截图起一个不会重复的文件名（精确到毫秒）。"""
    now = datetime.now()
    stamp = f"{now:%Y%m%d-%H%M%S}-{now.microsecond // 1000:03d}"
    return SHOTS_DIR / check_name(name) / f"{stamp}.png"


def saved_region_names() -> list[str]:
    """已经保存过的区域名字。"""
    return sorted(p.stem for p in REGIONS_DIR.glob("*.json"))
