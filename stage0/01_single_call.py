"""第一次最简单的大模型调用。"""

from stage0.llm_client import chat, explain_api_error


def main() -> None:
    messages = [
        {
            "role": "system",
            "content": (
                "你是一名负责解释人工智能基础知识的助教。"
                "回答应准确、简洁，并使用中文。"
            ),
        },
        {
            "role": "user",
            "content": "请用三句话解释什么是大语言模型。",
        },
    ]

    try:
        answer = chat(messages)
    except Exception as error:
        print(f"调用失败：{explain_api_error(error)}")
        return

    print("模型回答：")
    print(answer)


if __name__ == "__main__":
    main()