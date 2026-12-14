"""动作格式：模型用一段固定格式的 JSON 告诉我们下一步做什么。

所有模型都用同一套格式，所以换模型时这部分不用改。
"""

from dataclasses import dataclass

from ..jsonutil import extract_json_object


@dataclass(frozen=True)
class Click:
    """点击图片上的 (x, y)。坐标是模型看到的那张图上的像素。"""

    x: int
    y: int
    reason: str


@dataclass(frozen=True)
class NoAction:
    """现在不需要操作，或者目标不在图中。"""

    reason: str


Action = Click | NoAction


class ActionParseError(Exception):
    """模型的回答不是我们约定的格式。"""


def action_instructions(image_size: tuple[int, int]) -> str:
    """告诉模型该怎么回答的系统提示词。"""
    width, height = image_size
    return f"""你在帮用户操作电脑。你会看到一张屏幕区域的截图，尺寸是 {width}x{height} 像素。
坐标原点在图片左上角，x 向右增大，y 向下增大。

根据用户的目标决定下一步动作。只输出一个 JSON 对象，不要输出任何其他文字，也不要用代码块包裹。

需要点击时输出：
{{"action": "click", "x": 整数, "y": 整数, "reason": "一句话说明"}}
x 和 y 是要点击的位置在这张图片上的绝对像素坐标，取目标的中心点。

目标不在图中，或者现在不需要任何操作时输出：
{{"action": "none", "reason": "一句话说明"}}"""


def parse_action(text: str, image_size: tuple[int, int]) -> Action:
    """把模型的回答解析成动作；格式不对就抛出 ActionParseError。"""
    try:
        data = extract_json_object(text)
    except ValueError as e:
        raise ActionParseError(str(e)) from e

    kind = data.get("action")
    reason = str(data.get("reason", ""))

    if kind == "none":
        return NoAction(reason)

    if kind == "click":
        x, y = data.get("x"), data.get("y")
        # bool 在 Python 里也算数字，要单独排除
        if not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (x, y)):
            raise ActionParseError(f"click 缺少数字坐标：{text!r}")
        width, height = image_size
        # 坐标稍微出界时拉回图片范围内，避免点到区域外面
        return Click(
            x=min(max(round(x), 0), width - 1),
            y=min(max(round(y), 0), height - 1),
            reason=reason,
        )

    raise ActionParseError(f"不认识的动作 {kind!r}：{text!r}")
