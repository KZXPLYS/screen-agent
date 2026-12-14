"""任务：每个任务一份提示词和决策逻辑，例如扑克、微信回复。"""

from .instruct import Decision, decide

__all__ = ["Decision", "decide"]
