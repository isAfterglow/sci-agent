"创建大模型客户端，封装文本调用"
from typing import Any

import openai
from openai import OpenAI

from stage0.config import settings

def create_client() -> OpenAI:
    client_options: dict[str,Any]={
        'api_key':settings.api_key,
        "timeout":30.0,
        "max_retries":2,
    }
    
    if settings.base_url:
        client_options["base_url"]=settings.base_url

    return OpenAI(**client_options)

client=create_client()

def chat(messages:list[dict[str,str]]) -> str:
    """
    调用 Chat Completions API。

    Args:
        messages: 包含 system、user、assistant 消息的列表。

    Returns:
        模型生成的文本。

    Raises:
        RuntimeError: 模型未返回文本。
        OpenAI SDK 异常: 网络、鉴权、限流等问题。
    """
    
    completion=client.chat.completions.create(
        model=settings.model,
        messages=messages,
    )
    
    content=completion.choices[0].message.content
    
    if not content:
        raise RuntimeError("模型调用成功，但无返回内容")
    
    return content.strip()


def explain_api_error(error: Exception) -> str:
    """把常见 API 异常转换成容易理解的提示。"""

    if isinstance(error, openai.AuthenticationError):
        return "API 鉴权失败，请检查 OPENAI_API_KEY。"

    if isinstance(error, openai.PermissionDeniedError):
        return "当前 API Key 没有调用该模型或接口的权限。"

    if isinstance(error, openai.RateLimitError):
        return "请求触发 429 限流，请检查调用频率、账户额度或代理服务限制。"

    if isinstance(error, openai.APITimeoutError):
        return "模型请求超时，请检查网络、模型响应速度或 timeout 设置。"

    if isinstance(error, openai.APIConnectionError):
        return "无法连接模型服务，请检查网络和 OPENAI_BASE_URL。"

    if isinstance(error, openai.NotFoundError):
        return "接口或模型不存在，请检查 OPENAI_BASE_URL 和 OPENAI_MODEL。"

    if isinstance(error, openai.APIStatusError):
        return (
            f"模型服务返回异常状态码：{error.status_code}；"
            f"request_id={error.request_id}"
        )

    return f"未知调用错误：{type(error).__name__}: {error}"