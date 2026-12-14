"""读牌：让模型把牌桌截图读成结构化的事实。"""

from PIL import Image

from ...models import Reply, VisionModel
from .reading import TableReading, parse_reading

READ_INSTRUCTIONS = """你是德州扑克牌桌的读图助手。你会看到一张牌桌截图，画面底部中间的玩家是“我”。
只读出画面上直接能看到的事实，不要分析打法，也不要猜测看不清的内容。
只输出一个 JSON 对象，不要输出任何其他文字，也不要用代码块包裹。格式如下：

{
  "hero_cards": ["Ac", "Qh"],
  "board": ["7h", "8c", "2d"],
  "pot": 3.2,
  "stack_unit": "bb",
  "big_blind": null,
  "dealer_button": {"x": 545, "y": 740},
  "seats": [
    {"name": "玩家名", "stack": 11.4, "folded": false, "x": 680, "y": 800}
  ]
}

字段说明：
- 牌的写法：点数（2 到 9、T、J、Q、K、A）加花色字母（s 黑桃、h 红桃、d 方块、c 梅花）。例如 "Th" 是红桃 10。
- hero_cards：我面前正面朝上的两张底牌。我面前没有牌时填 []。
- board：桌面中间的公共牌，从左到右。没有公共牌时填 []。
- pot：“底池”字样旁边的数字，只填数字。画面上看不到时填 null。
- stack_unit：玩家的筹码数字后面带 BB 字样时填 "bb"，否则填 "chips"。
- big_blind：stack_unit 是 "chips" 时，填大盲注的金额（画面上的盲注信息里两个数中较大的那个）；stack_unit 是 "bb" 或画面上看不到时填 null。
- dealer_button：庄家按钮（写着 D 的圆形标记）的中心在图片上的位置，绝对像素坐标，原点在图片左上角。画面上找不到时填 null。
- seats：这一手牌的所有玩家，包括我自己和已经弃牌的玩家，不包括空座位。顺序不限。
  - name：玩家名字，照原样抄写。
  - stack：玩家名字旁边显示的筹码数字，只填数字。显示的是“全押”等文字而没有数字时填 null。
  - folded：这个玩家是否已经弃牌（名字旁有“弃牌”字样）。
  - x、y：这个玩家的名字在图片上的位置，绝对像素坐标，原点在图片左上角。"""

READ_PROMPT = "读出这张牌桌截图。"


def read_table(model: VisionModel, image: Image.Image) -> tuple[TableReading, Reply]:
    """让模型读一张牌桌截图。读数格式不对或自相矛盾时抛出 ReadingError。"""
    reply = model.ask(image, READ_PROMPT, system=READ_INSTRUCTIONS)
    return parse_reading(reply.text), reply
