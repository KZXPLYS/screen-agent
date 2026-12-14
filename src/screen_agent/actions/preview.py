"""在截图上画出“打算点这里”的标记，用来在真正点击之前人工检查准不准。"""

from PIL import Image, ImageDraw


def draw_marker(image: Image.Image, x: int, y: int) -> Image.Image:
    """返回一张新图：在 (x, y) 画一个红色的圆圈加十字，原图不变。"""
    marked = image.copy()
    draw = ImageDraw.Draw(marked)
    # 标记大小跟着图片大小走，大图上也能一眼看到
    radius = max(12, min(image.size) // 40)
    arm = radius * 2

    def cross_and_circle(color: str, width: int) -> None:
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), outline=color, width=width)
        draw.line((x - arm, y, x + arm, y), fill=color, width=width)
        draw.line((x, y - arm, x, y + arm), fill=color, width=width)

    # 先画一圈白色粗边，再画红色，这样在深色和浅色背景上都看得清
    cross_and_circle("white", 7)
    cross_and_circle("red", 3)
    return marked
