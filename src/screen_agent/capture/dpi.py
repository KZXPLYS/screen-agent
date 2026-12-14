"""显示缩放（DPI）处理。

Windows 在 150% 缩放下，默认会对程序“撒谎”：把屏幕报告得比实际小，
坐标也跟着缩小。声明“本程序自己处理缩放”之后，拿到的就都是真实的物理像素，
截图坐标、鼠标坐标、点击坐标才能对得上。
"""

import ctypes

_PER_MONITOR_AWARE = 2


def enable_dpi_awareness() -> None:
    """声明本程序自己处理显示缩放。必须在创建任何窗口之前调用，重复调用无害。"""
    ctypes.windll.shcore.SetProcessDpiAwareness(_PER_MONITOR_AWARE)


def system_scale() -> float:
    """当前显示缩放比例，150% 返回 1.5。"""
    return ctypes.windll.user32.GetDpiForSystem() / 96
