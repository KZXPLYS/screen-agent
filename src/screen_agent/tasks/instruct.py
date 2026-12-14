"""最简单的任务：给一句目标（例如“点击加注按钮”），让模型看图决定下一步动作。"""

from dataclasses import dataclass

from PIL import Image

from ..actions import Action, action_instructions, parse_action
from ..models import Reply, VisionModel


@dataclass(frozen=True)
class Decision:
    action: Action
    reply: Reply  # 模型的原始回答和开销，方便排查和记账


def decide(model: VisionModel, image: Image.Image, goal: str) -> Decision:
    """让模型看图并按目标决定动作。回答格式不对时抛出 ActionParseError。"""
    # 先缩好图，才能把模型实际看到的尺寸写进提示词
    sent = model.fit(image)
    reply = model.ask(sent, goal, system=action_instructions(sent.size))
    return Decision(action=parse_action(reply.text, reply.image_size), reply=reply)
