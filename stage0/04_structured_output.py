"""要求模型输出 JSON，并使用 Pydantic 校验。"""

from typing import Literal

from pydantic import BaseModel, Field, ValidationError

from stage0.llm_client import chat, explain_api_error


class IntentResult(BaseModel):
    """模型任务分类结果。"""

    intent: Literal[
        "general_qa",
        "paper_search",
        "database_query",
        "data_analysis",
        "model_inference",
    ]

    reason: str = Field(
        min_length=1,
        description="选择该任务类型的原因",
    )

    keywords: list[str] = Field(
        default_factory=list,
        description="从用户问题中提取的关键词",
    )


def classify_intent(user_query: str) -> IntentResult:
    prompt = f"""
请判断下面的用户问题属于哪一种任务类型。

允许的任务类型：
- general_qa：普通知识问答
- paper_search：需要检索论文或文献
- database_query：需要查询结构化数据库
- data_analysis：需要分析 CSV、Excel 或实验数据
- model_inference：需要调用预测模型

用户问题：
{user_query}

只返回合法 JSON，不要添加 Markdown 代码块，也不要解释。

返回格式：
{{
  "intent": "任务类型",
  "reason": "判断原因",
  "keywords": ["关键词1", "关键词2"]
}}
""".strip()

    messages = [
        {
            "role": "system",
            "content": (
                "你是任务分类器。"
                "必须严格输出 JSON，不得输出其他内容。"
            ),
        },
        {
            "role": "user",
            "content": prompt,
        },
    ]

    response_text = chat(messages)

    # 先解析 JSON，再验证字段类型和允许值。
    return IntentResult.model_validate_json(response_text)


def main() -> None:
    test_queries = [
        "PatchTST 在长序列预测中有什么创新？",
        "查询数据库中低密度材料实验的数量。",
        "分析我上传的温度 CSV，计算最大误差。",
        "用已经训练好的模型预测未来 20 步 SOH。",
        "什么是过拟合？",
    ]

    for query in test_queries:
        print("=" * 70)
        print(f"问题：{query}")

        try:
            result = classify_intent(query)

        except ValidationError as error:
            print("模型返回内容不符合数据结构：")
            print(error)
            continue

        except Exception as error:
            print(f"调用失败：{explain_api_error(error)}")
            continue

        print(f"任务类型：{result.intent}")
        print(f"判断原因：{result.reason}")
        print(f"关键词：{result.keywords}")


if __name__ == "__main__":
    main()