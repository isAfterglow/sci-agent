"""读取并校验大模型配置。"""

from dataclasses import dataclass
import os
from typing import Literal

from dotenv import load_dotenv


load_dotenv()


ProviderName = Literal["openai", "ollama"]


@dataclass(frozen=True)
class Settings:
    """当前大模型连接配置。"""

    provider: ProviderName
    api_key: str
    model: str
    base_url: str


def require_env(name: str) -> str:
    """
    读取必需的环境变量。

    Args:
        name: 环境变量名称。

    Returns:
        去除前后空格后的环境变量值。

    Raises:
        RuntimeError: 环境变量不存在或为空。
    """

    value = os.getenv(name, "").strip()

    if not value:
        raise RuntimeError(f"缺少环境变量：{name}")

    return value


def load_settings() -> Settings:
    """根据 LLM_PROVIDER 加载对应模型配置。"""

    provider = os.getenv("LLM_PROVIDER", "ollama").strip().lower()

    if provider == "openai":
        return Settings(
            provider="openai",
            api_key=require_env("OPENAI_API_KEY"),
            model=require_env("OPENAI_MODEL"),
            base_url=os.getenv(
                "OPENAI_BASE_URL",
                "https://api.openai.com/v1",
            ).strip(),
        )

    if provider == "ollama":
        return Settings(
            provider="ollama",
            # 本地 Ollama 不校验该 Key，
            # 但 OpenAI SDK 要求 api_key 不能为空。
            api_key=os.getenv(
                "OLLAMA_API_KEY",
                "ollama",
            ).strip() or "ollama",
            model=require_env("OLLAMA_MODEL"),
            base_url=os.getenv(
                "OLLAMA_BASE_URL",
                "http://localhost:11434/v1",
            ).strip(),
        )

    raise RuntimeError(
        f"不支持的 LLM_PROVIDER：{provider}。"
        "当前只支持 openai 或 ollama。"
    )


settings = load_settings()