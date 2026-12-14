"""发给模型之前的图片处理：缩到模型的限制以内，再编码成文本。

为什么要自己缩：图片超过模型的限制时，服务端会悄悄把它缩小，
模型返回的坐标就是“缩小后那张图”上的坐标。我们自己先缩好，
就能确切知道模型看到的图是多大，坐标才能准确换算回屏幕。
"""

import base64
import io
import math

from PIL import Image

# Claude 把图片切成 28x28 像素的小块，每块算 1 个图片 token
PATCH = 28

# PNG 超过这个大小就改用 JPEG，避免单张图片过大被拒绝（保守取值）
_MAX_PNG_BYTES = 4 * 1024 * 1024


def visual_tokens(width: int, height: int) -> int:
    """一张 width x height 的图片要花多少个图片 token。"""
    return math.ceil(width / PATCH) * math.ceil(height / PATCH)


def fit_size(width: int, height: int, max_edge: int, max_tokens: int) -> tuple[int, int]:
    """图片在“最长边不超过 max_edge、图片 token 不超过 max_tokens”下能保留的最大尺寸。

    保持长宽比。算法来自 Claude 的官方文档，要保留 Python 的 round()。
    """

    def fits(w: int, h: int) -> bool:
        return (
            math.ceil(w / PATCH) * PATCH <= max_edge
            and math.ceil(h / PATCH) * PATCH <= max_edge
            and visual_tokens(w, h) <= max_tokens
        )

    if fits(width, height):
        return width, height
    if height > width:
        h, w = fit_size(height, width, max_edge, max_tokens)
        return w, h
    aspect = width / height
    lo, hi = 1, width  # lo 一定放得下，hi 一定放不下，二分找边界
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if fits(mid, max(round(mid / aspect), 1)):
            lo = mid
        else:
            hi = mid
    return lo, max(round(lo / aspect), 1)


def fit_image(image: Image.Image, max_edge: int, max_tokens: int) -> Image.Image:
    """把图片缩到限制以内；本来就在限制内则原样返回。"""
    size = fit_size(*image.size, max_edge, max_tokens)
    if size == image.size:
        return image
    return image.resize(size, Image.Resampling.LANCZOS)


def encode_image(image: Image.Image) -> tuple[str, str]:
    """把图片编码成 (类型, base64 文本)，这是 API 接收图片的格式。"""
    buffer = io.BytesIO()
    image.save(buffer, "PNG")  # PNG 无损，界面上的小字不会糊
    media_type = "image/png"
    if buffer.tell() > _MAX_PNG_BYTES:
        buffer = io.BytesIO()
        image.convert("RGB").save(buffer, "JPEG", quality=90)
        media_type = "image/jpeg"
    return media_type, base64.standard_b64encode(buffer.getvalue()).decode("ascii")
