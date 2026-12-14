"""Claude 适配器：通过 Anthropic 官方 SDK 调用 Claude。"""

import time

import anthropic
from PIL import Image

from .base import ModelRefused, Reply
from .image import encode_image, fit_image

# 每百万 token 的价格（美元）：(输入, 输出)。2026-11 的官方价格，调价后要更新。
_PRICES = {
    "claude-opus-5-5": (4.00, 20.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-sonnet-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
}

# 被安全系统拒绝的请求，由服务端自动换一个模型重试
_FALLBACK_BETA = "server-side-fallback-2026-07-01"
# 这些模型不支持上面的自动重试，请求里不能带这个参数
_NO_FALLBACK = {"claude-haiku-5-5"}


class ClaudeModel:
    # Claude 4.7 及之后的模型的图片限制：最长边 2576 像素，最多 4784 个图片 token
    MAX_EDGE = 2576
    MAX_VISUAL_TOKENS = 4784

    def __init__(
        self,
        model: str = "claude-sonnet-5-5",
        effort: str = "low",
        client: anthropic.Anthropic | None = None,
    ) -> None:
        """effort 控制模型思考多少。读屏幕属于信息提取，官方建议从 low 起步。"""
        self.model = model
        self.effort = effort
        # 不传参数时，SDK 自己从环境变量 ANTHROPIC_API_KEY 读取密钥
        self._client = client or anthropic.Anthropic()

    def fit(self, image: Image.Image) -> Image.Image:
        return fit_image(image, self.MAX_EDGE, self.MAX_VISUAL_TOKENS)

    def ask(
        self, image: Image.Image, prompt: str, system: str | None = None
    ) -> Reply:
        sent = self.fit(image)  # 已经缩好的图再缩一次不会变
        media_type, data = encode_image(sent)

        request = {
            "model": self.model,
            "max_tokens": 16000,
            "output_config": {"effort": self.effort},
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": media_type,
                                "data": data,
                            },
                        },
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
        }
        if system:
            request["system"] = system

        start = time.perf_counter()
        if self.model in _NO_FALLBACK:
            response = self._client.messages.create(**request)
        else:
            response = self._client.beta.messages.create(
                **request, betas=[_FALLBACK_BETA], fallbacks="default"
            )
        seconds = time.perf_counter() - start

        # 先看是不是被拒绝了，再读内容
        if response.stop_reason == "refusal":
            details = response.stop_details
            reason = details.explanation if details and details.explanation else "未说明原因"
            raise ModelRefused(f"模型拒绝了这次请求：{reason}")

        text = "".join(block.text for block in response.content if block.type == "text")
        usage = response.usage
        return Reply(
            text=text,
            model=response.model,
            image_size=sent.size,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            seconds=seconds,
            cost_usd=_cost(response.model, usage.input_tokens, usage.output_tokens),
        )


def _cost(model: str, input_tokens: int, output_tokens: int) -> float | None:
    price = _PRICES.get(model)
    if price is None:
        return None
    return (input_tokens * price[0] + output_tokens * price[1]) / 1_000_000
