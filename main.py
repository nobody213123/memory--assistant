"""
命令行交互入口
功能：启动 AI 对话助手，处理用户输入和输出，提供友好的交互界面
"""
from config import DASHSCOPE_API_KEY
from agent import AssistantAgent


def main():
    """主函数：程序启动入口"""

    # =====================
    # 第一步：检查 API Key
    # =====================
    if not DASHSCOPE_API_KEY:
        print("=" * 60)
        print("  [错误] 未找到 DASHSCOPE_API_KEY 环境变量")
        print()
        print("  请先配置 API Key，两种方式任选其一：")
        print()
        print("  方式一：编辑项目根目录的 .env 文件，填入你的 Key")
        print("    DASHSCOPE_API_KEY=你的API Key")
        print()
        print("  方式二：在终端设置为环境变量")
        print("    export DASHSCOPE_API_KEY='your-api-key-here'")
        print("=" * 60)
        return

    # =====================
    # 第二步：初始化助手
    # =====================
    print("正在初始化 AI 对话助手...")
    try:
        agent = AssistantAgent()
    except Exception as e:
        print(f"初始化失败：{e}")
        print("请检查网络连接和 API Key 是否有效")
        return

    # =====================
    # 第三步：欢迎界面
    # =====================
    print("=" * 60)
    print("  AI 对话助手已启动")
    print("  输入 exit 或 quit 退出程序")
    print("=" * 60)

    # =====================
    # 第四步：对话循环
    # =====================
    while True:
        # 获取用户输入
        try:
            user_input = input("\n你：").strip()
        except (EOFError, KeyboardInterrupt):
            # Ctrl+D 或 Ctrl+C 时优雅退出
            print()
            print("再见！")
            break

        # 检查退出条件
        if user_input.lower() in ("exit", "quit"):
            print("再见！")
            break

        # 跳过空输入（直接按回车）
        if not user_input:
            continue

        # 调用助手生成回答
        print("助手：", end="", flush=True)
        try:
            response = agent.chat(user_input)
            print(response)
        except Exception as e:
            print(f"发生未知错误：{e}")

        # 打印分隔线，让每轮对话清晰可辨
        print()
        print("-" * 60)


if __name__ == "__main__":
    main()
