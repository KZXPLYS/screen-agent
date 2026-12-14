"""屏幕上的一块矩形区域，以及只截这一块的函数。"""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import mss
from PIL import Image

from .dpi import enable_dpi_awareness


@dataclass(frozen=True)
class Region:
    """屏幕上的一块矩形，单位是物理像素，原点在主显示器左上角。"""

    left: int
    top: int
    width: int
    height: int

    def save(self, path: Path) -> None:
        """把区域存成 JSON，下次不用重新框选。"""
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self)), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "Region":
        return cls(**json.loads(path.read_text(encoding="utf-8")))


def grab(region: Region) -> Image.Image:
    """只截取 region 这一块，屏幕其他部分不会被读取。"""
    enable_dpi_awareness()
    with mss.MSS() as sct:
        shot = sct.grab(asdict(region))
    # mss 给的是 BGRA 字节，转成 Pillow 常用的 RGB 图片
    return Image.frombytes("RGB", shot.size, shot.bgra, "raw", "BGRX")
