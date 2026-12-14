"""scripts/ 里的脚本共用的小工具：读区域、检查密钥、把错误翻译成人话。"""

import os
import sys
from collections.abc import Callable
from pathlib import Path
from typing import TypeVar

import anthropic
from PIL import Image

from .actions import ActionParseError
from .capture import Region
from .config import load_env
from .models import ModelRefused, Reply
from .paths import PROJECT_DIR, new_shot_path, region_path

T = TypeVar("T")


def load_region_or_exit(name: str) -> Region:
    path = region_path(name)
    if not path.exists():
        sys.exit(f"还没有名为 {name} 的区域，先运行：python scripts/select_region.py {name}")
    return Region.load(path)


def require_api_key() -> None:
    """读取 .env；没有密钥就给出配置方法并退出。要在截图之前调用。"""
    load_env()
    if not os.environ.get("ANTHROPIC_API_KEY"):
        sys.exit(
            "没有找到 API 密钥。\n"
            f"请把 {PROJECT_DIR / '.env.example'} 复制一份，改名为 .env，\n"
            "再把密钥粘贴到 ANTHROPIC_API_KEY= 的后面。"
        )


def save_shot(image: Image.Image, name: str) -> Path:
    path = new_shot_path(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)
    return path


def call_or_exit(call: Callable[[], T]) -> T:
    """执行一次模型调用；出错时打印一句能看懂的说明并退出。"""
    try:
        return call()
    except ModelRefused as e:
        sys.exit(str(e))
    except ActionParseError as e:
        sys.exit(f"模型的回答不符合约定的格式：{e}")
    except anthropic.AuthenticationError:
        sys.exit("密钥无效：请检查 .env 里的 ANTHROPIC_API_KEY 是否完整、有没有多余的空格或引号。")
    except anthropic.PermissionDeniedError as e:
        sys.exit(f"这个密钥没有权限：{e.message}")
    except anthropic.RateLimitError:
        sys.exit("请求太频繁，被限流了，稍等一会儿再试。")
    except anthropic.APIStatusError as e:
        # 额度不足也在这里：提示信息里会出现 credit balance
        sys.exit(f"API 返回错误（{e.status_code}）：{e.message}")
    except anthropic.APIConnectionError:
        sys.exit("连不上 API：请检查网络。")


def usage_line(reply: Reply) -> str:
    cost = f"约 ${reply.cost_usd:.4f}" if reply.cost_usd is not None else "价格未知"
    return (
        f"{reply.model}，用时 {reply.seconds:.1f} 秒，"
        f"输入 {reply.input_tokens} token，输出 {reply.output_tokens} token，{cost}"
    )
