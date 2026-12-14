"""用鼠标在屏幕上框选一块区域。

做法：铺一层盖住整个屏幕的半透明窗口，在上面按住左键拖出一个矩形，
松开后把矩形换算成屏幕坐标返回。
"""

import tkinter as tk

import mss

from .dpi import enable_dpi_awareness
from .region import Region

# 小于这个边长的框多半是误点，忽略并让用户重新拖
MIN_SIZE = 10


class _Selector:
    def __init__(self) -> None:
        enable_dpi_awareness()

        # monitors[0] 是所有显示器拼成的大画布；它的左上角不一定是 (0, 0)
        with mss.MSS() as sct:
            virtual = sct.monitors[0]
        self._origin_x = virtual["left"]
        self._origin_y = virtual["top"]

        self.result: Region | None = None
        self._start: tuple[int, int] | None = None
        self._rect: int | None = None

        self.root = tk.Tk()
        self.root.overrideredirect(True)  # 去掉标题栏和边框
        self.root.geometry(
            f"{virtual['width']}x{virtual['height']}"
            f"+{virtual['left']}+{virtual['top']}"
        )
        self.root.attributes("-topmost", True)
        self.root.attributes("-alpha", 0.3)

        self.canvas = tk.Canvas(
            self.root, bg="black", highlightthickness=0, cursor="crosshair"
        )
        self.canvas.pack(fill="both", expand=True)
        self.canvas.create_text(
            virtual["width"] // 2,
            80,
            text="按住鼠标左键拖动框选区域    Esc 或右键取消",
            fill="white",
            font=("Microsoft YaHei UI", 20),
        )

        self.canvas.bind("<ButtonPress-1>", self._on_press)
        self.canvas.bind("<B1-Motion>", self._on_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_release)
        self.canvas.bind("<ButtonPress-3>", self._cancel)
        self.root.bind("<Escape>", self._cancel)
        self.root.focus_force()

    def _on_press(self, event: tk.Event) -> None:
        self._start = (event.x, event.y)
        if self._rect is not None:
            self.canvas.delete(self._rect)
        self._rect = self.canvas.create_rectangle(
            event.x, event.y, event.x, event.y, outline="red", width=3
        )

    def _on_drag(self, event: tk.Event) -> None:
        if self._start is not None and self._rect is not None:
            self.canvas.coords(self._rect, *self._start, event.x, event.y)

    def _on_release(self, event: tk.Event) -> None:
        if self._start is None:
            return
        x0, y0 = self._start
        self._start = None
        # 不管从哪个角往哪个方向拖，都整理成“左上角 + 宽高”
        left, top = min(x0, event.x), min(y0, event.y)
        width, height = abs(event.x - x0), abs(event.y - y0)
        if width < MIN_SIZE or height < MIN_SIZE:
            return  # 框太小，留在界面上让用户重新拖
        # 画布坐标 + 画布左上角在屏幕上的位置 = 屏幕坐标
        self.result = Region(
            left + self._origin_x, top + self._origin_y, width, height
        )
        self.root.destroy()

    def _cancel(self, _event: tk.Event) -> None:
        self.root.destroy()

    def run(self) -> Region | None:
        self.root.mainloop()
        return self.result


def select_region() -> Region | None:
    """弹出框选界面，返回选中的区域；用户取消则返回 None。"""
    return _Selector().run()
