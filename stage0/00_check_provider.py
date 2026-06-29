"""检查当前模型提供方及连接状态。"""

from stage0.config import settings
from stage0.llm_client import client, explain_api_error


def main() -> None:
    print("=" * 60)
    print("当前模型配置")
    print("=" * 60)

    print(f"Provider : {settings.provider}")
    print(f"Model    : {settings.model}")
    print(f"Base URL : {settings.base_url}")

    try:
        models = client.models.list()
    except Exception as error:
        print()
        print(f"连接失败：{explain_api_error(error)}")
        return

    model_names = [model.id for model in models.data]

    print()
    print("连接成功。")
    print("服务中可用的部分模型：")

    for model_name in model_names[:20]:
        print(f"  - {model_name}")

    if settings.model not in model_names:
        print()
        print(
            f"警告：当前配置的模型 {settings.model!r} "
            "没有出现在服务返回的模型列表中。"
        )
        print("请检查模型名称是否填写正确。")
    else:
        print()
        print(f"当前模型 {settings.model!r} 可用。")


if __name__ == "__main__":
    main()