"""坐标换算与动作执行：把模型给的图上坐标换算成屏幕坐标，再点击或输入文字。"""

from .coords import image_to_region, region_to_screen
from .preview import draw_marker
from .schema import (
    Action,
    ActionParseError,
    Click,
    NoAction,
    action_instructions,
    parse_action,
)

__all__ = [
    "Action",
    "ActionParseError",
    "Click",
    "NoAction",
    "action_instructions",
    "draw_marker",
    "image_to_region",
    "parse_action",
    "region_to_screen",
]
