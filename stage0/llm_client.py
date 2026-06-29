"""统一的大模型客户端。"""

from typing import Any

import openai
from openai import OpenAI

from stage0.config import settings


def create_client() -> OpenAI:
    """
    创建统一模型客户端。

    OpenAI 和 Ollama 都通过 OpenAI-compatible 接口调用。
    """

    client_options: dict[str, Any] = {
        "api_key": settings.api_key,
        "base_url": settings.base_url,
        "timeout": 120.0,
        "max_retries": 2,
    }

    return OpenAI(**client_options)


client = create_client()


def chat(
    messages: list[dict[str, str]],
    temperature: float = 0.2,
) -> str:
    """
    调用大模型完成对话。

    Args:
        messages: 对话消息列表。
        temperature: 生成随机性。

    Returns:
        模型生成的文本。
    """

    completion = client.chat.completions.create(
        model=settings.model,
        messages=messages,
        temperature=temperature,
    )

    content = completion.choices[0].message.content

    if not content:
        raise RuntimeError("模型调用成功，但没有返回文本内容。")

    return content.strip()


def explain_api_error(error: Exception) -> str:
    """把常见 API 异常转换成容易理解的提示。"""

    if isinstance(error, openai.AuthenticationError):
        if settings.provider == "ollama":
            return (
                "Ollama 接口返回鉴权异常，请检查 "
                "OLLAMA_BASE_URL 是否填写正确。"
            )

        return "API 鉴权失败，请检查 OPENAI_API_KEY。"

    if isinstance(error, openai.PermissionDeniedError):
        return "当前服务拒绝访问该模型。"

    if isinstance(error, openai.RateLimitError):
        return "请求触发限流，请检查调用频率或远程账户额度。"

    if isinstance(error, openai.APITimeoutError):
        return (
            f"{settings.provider} 模型请求超时。"
            "本地模型可能仍在加载，或者模型生成速度较慢。"
        )

    if isinstance(error, openai.APIConnectionError):
        if settings.provider == "ollama":
            return (
                "无法连接 Ollama。请确认 Ollama 已启动，"
                "并检查 OLLAMA_BASE_URL。"
            )

        return "无法连接远程模型服务，请检查网络和 OPENAI_BASE_URL。"

    if isinstance(error, openai.NotFoundError):
        return (
            f"找不到模型或接口。当前模型：{settings.model}，"
            f"当前地址：{settings.base_url}"
        )

    if isinstance(error, openai.APIStatusError):
        return (
            f"模型服务返回异常状态码：{error.status_code}；"
            f"request_id={error.request_id}"
        )

    return f"未知调用错误：{type(error).__name__}: {error}"