"""坐标换算：模型看到的图 -> 选中的区域 -> 整个屏幕。

三套坐标：
    图上坐标    模型看到的那张图（可能被缩小过）上的像素，模型返回的就是这个
    区域内坐标  以选中区域的左上角为原点的真实像素
    屏幕坐标    以主显示器左上角为原点的真实像素，点击时用这个
"""

from ..capture import Region


def image_to_region(
    x: int, y: int, image_size: tuple[int, int], region: Region
) -> tuple[int, int]:
    """图上坐标 -> 区域内坐标。图被缩小过的话，按比例放大回去。"""
    image_width, image_height = image_size
    return (
        round(x * region.width / image_width),
        round(y * region.height / image_height),
    )


def region_to_screen(x: int, y: int, region: Region) -> tuple[int, int]:
    """区域内坐标 -> 屏幕坐标。加上区域左上角在屏幕上的位置。"""
    return region.left + x, region.top + y
