"""最小命令行聊天程序。"""

from stage0.llm_client import chat, explain_api_error


SYSTEM_PROMPT = """
你是一名科研与人工智能学习助手。

回答要求：
1. 使用中文；
2. 先回答核心问题；
3. 涉及代码时给出可执行示例；
4. 不确定时明确指出不确定性；
5. 不编造论文、数据或实验结果。
""".strip()


def print_help() -> None:
    print(
        "\n可用命令：\n"
        "  /help     查看命令\n"
        "  /history  查看当前对话历史\n"
        "  /clear    清空对话历史\n"
        "  /exit     退出程序\n"
    )


def print_history(messages: list[dict[str, str]]) -> None:
    print("\n当前对话历史：")

    for index, message in enumerate(messages[1:], start=1):
        role = message["role"]
        content = message["content"]

        print(f"\n[{index}] {role}")
        print(content)


def main() -> None:
    messages: list[dict[str, str]] = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT,
        }
    ]

    print("最小 LLM 命令行应用")
    print("输入 /help 查看命令。")

    while True:
        try:
            user_input = input("\n你：").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n程序已退出。")
            break

        if not user_input:
            continue

        if user_input == "/exit":
            print("程序已退出。")
            break

        if user_input == "/help":
            print_help()
            continue

        if user_input == "/history":
            print_history(messages)
            continue

        if user_input == "/clear":
            messages = [
                {
                    "role": "system",
                    "content": SYSTEM_PROMPT,
                }
            ]
            print("对话历史已清空。")
            continue

        messages.append(
            {
                "role": "user",
                "content": user_input,
            }
        )

        try:
            # 为防止历史无限增长，只发送系统提示词和最近 10 条消息。
            request_messages = [
                messages[0],
                *messages[1:][-10:],
            ]

            answer = chat(request_messages)

        except Exception as error:
            print(f"\n调用失败：{explain_api_error(error)}")

            # 调用失败时移除刚加入的用户消息，避免污染历史。
            messages.pop()
            continue

        messages.append(
            {
                "role": "assistant",
                "content": answer,
            }
        )

        print(f"\n助手：{answer}")


if __name__ == "__main__":
    main()