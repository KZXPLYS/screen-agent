"""从模型的回答里取出 JSON。"""

import json


def extract_json_object(text: str) -> dict:
    """取出回答里的 JSON 对象；找不到或格式不对时抛出 ValueError。

    模型偶尔会在 JSON 前后多写几个字或加代码块，所以只取第一个 { 到最后一个 } 之间的部分。
    """
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        raise ValueError(f"回答里没有 JSON：{text!r}")
    try:
        data = json.loads(text[start : end + 1])
    except json.JSONDecodeError as e:
        raise ValueError(f"JSON 格式错误（{e}）：{text!r}") from e
    if not isinstance(data, dict):
        raise ValueError(f"JSON 不是一个对象：{text!r}")
    return data
