"""所有模型共用的接口：给一张图和一段提示词，拿回一段文字。

框架的其他部分只认这个接口，不关心背后是 Claude 还是本地模型。
以后接入新模型，只要再写一个有同样 ask() 方法的类。
"""

from dataclasses import dataclass
from typing import Protocol

from PIL import Image


@dataclass(frozen=True)
class Reply:
    """模型的一次回答，以及这次调用的开销。"""

    text: str
    model: str  # 实际作答的模型
    image_size: tuple[int, int]  # 实际发给模型的图片尺寸；模型给的坐标以这张图为准
    input_tokens: int
    output_tokens: int
    seconds: float
    cost_usd: float | None  # 估算花费；不知道价格时为 None


class ModelRefused(Exception):
    """模型拒绝回答这次请求。"""


class VisionModel(Protocol):
    """能看图的模型。"""

    def fit(self, image: Image.Image) -> Image.Image:
        """把图片缩到本模型的限制以内，返回模型实际会看到的那张图。"""
        ...

    def ask(
        self, image: Image.Image, prompt: str, system: str | None = None
    ) -> Reply: ...
