"""读取并校验项目配置。"""

from dataclasses import dataclass
import os

from dotenv import load_dotenv


load_dotenv()

@dataclass(frozen=True)
class Settings:
    """大模型连接配置。"""

    api_key: str
    model: str
    base_url: str | None


def load_settings() -> Settings:
    """从环境变量读取配置，并检查必填项。"""

    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    model = os.getenv("OPENAI_MODEL", "").strip()
    base_url = os.getenv("OPENAI_BASE_URL", "").strip() or None

    missing_fields: list[str] = []

    if not api_key:
        missing_fields.append("OPENAI_API_KEY")

    if not model:
        missing_fields.append("OPENAI_MODEL")

    if missing_fields:
        fields = ", ".join(missing_fields)
        raise RuntimeError(f"缺少环境变量：{fields}")

    return Settings(
        api_key=api_key,
        model=model,
        base_url=base_url,
    )


settings = load_settings()