"""区域截图：只截取选中的窗口或区域，不读取屏幕其他部分。"""

from .region import Region, grab
from .selector import select_region

__all__ = ["Region", "grab", "select_region"]
