"""比较不同系统提示词对回答结果的影响。"""

from stage0.llm_client import chat, explain_api_error


QUESTION = "我的模型验证集误差高于训练集误差，可能是什么原因？"


PROMPTS = {
    "普通助手": (
        "你是一名乐于助人的人工智能助手，请使用中文回答。"
    ),
    "机器学习面试官": (
        "你是一名严格的机器学习面试官。"
        "回答时必须包含：问题判断、可能原因、排查顺序。"
        "不要只罗列术语。"
    ),
    "科研分析助手": (
        "你是一名科研数据分析助手。"
        "先说明现象是否一定代表过拟合，再列出需要检查的证据，"
        "最后给出下一步实验建议。"
    ),
}


def main() -> None:
    for prompt_name, system_prompt in PROMPTS.items():
        print("=" * 70)
        print(f"提示词类型：{prompt_name}")

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": QUESTION},
        ]

        try:
            answer = chat(messages)
        except Exception as error:
            print(f"调用失败：{explain_api_error(error)}")
            continue

        print(answer)
        print()


if __name__ == "__main__":
    main()