"""
Gradio Web 界面
为记忆助手提供 Web 聊天界面，保留全部记忆功能
不修改任何现有代码，完全兼容原有命令行工具
"""
import gradio as gr

from config import DASHSCOPE_API_KEY
from agent import AssistantAgent


# ============================================================
# 全局单例 Agent
# ============================================================
_agent: AssistantAgent | None = None


def get_agent() -> AssistantAgent:
    global _agent
    if _agent is None:
        _agent = AssistantAgent()
    return _agent


def load_memory_list() -> str:
    """读取全部已存储的长期记忆"""
    import config as cfg
    from langchain_dashscope import DashScopeEmbeddings
    from langchain_chroma import Chroma
    try:
        embeddings = DashScopeEmbeddings(model=cfg.EMBEDDING_MODEL, dashscope_api_key=cfg.DASHSCOPE_API_KEY)
        store = Chroma(collection_name="long_term_memory", embedding_function=embeddings, persist_directory=cfg.CHROMA_PERSIST_DIR)
        docs = store.get()
        if docs["documents"]:
            lines = [f"{i+1}. {d}" for i, d in enumerate(docs["documents"])]
            return f"**已存储的长期记忆（共 {len(lines)} 条）：**\n\n" + "\n".join(lines)
        return "*暂无已存储的记忆。*"
    except Exception as e:
        return f"读取失败：{e}"


def memory_count() -> str:
    """返回长期记忆条数（仅数字）"""
    import config as cfg
    from langchain_dashscope import DashScopeEmbeddings
    from langchain_chroma import Chroma
    try:
        embeddings = DashScopeEmbeddings(model=cfg.EMBEDDING_MODEL, dashscope_api_key=cfg.DASHSCOPE_API_KEY)
        store = Chroma(collection_name="long_term_memory", embedding_function=embeddings, persist_directory=cfg.CHROMA_PERSIST_DIR)
        return str(len(store.get()["documents"]))
    except Exception:
        return "?"


CSS = """
:root { --primary: #6366f1; --primary-hover: #4f46e5; --primary-bg: #eef2ff; --gray-50: #f9fafb; --gray-100: #f3f4f6; --gray-200: #e5e7eb; --gray-300: #d1d5db; --gray-600: #4b5563; --gray-800: #1f2937; --gray-900: #111827; --radius: 12px; --shadow: 0 1px 3px rgba(0,0,0,.06),0 1px 2px rgba(0,0,0,.04); --shadow-lg: 0 4px 24px rgba(0,0,0,.08); }
* { box-sizing: border-box; }
body { background: var(--gray-50) !important; font-family: -apple-system,"PingFang SC","Microsoft YaHei",sans-serif !important; }
.gradio-container { max-width: 800px !important; margin: 0 auto !important; padding: 16px 12px 0 !important; background: transparent !important; }

/* 顶部标题 */
.app-header { background: linear-gradient(135deg,#6366f1,#8b5cf6); border-radius: 16px; padding: 22px 28px; margin-bottom: 14px; box-shadow: var(--shadow-lg); color: #fff; display: flex; align-items: center; justify-content: space-between; }
.app-header h1 { margin: 0; font-size: 20px; font-weight: 700; letter-spacing: .3px; }
.app-header .sub { font-size: 12px; opacity: .8; margin-top: 3px; }
.app-badge { display: inline-flex; align-items: center; gap: 4px; background: rgba(255,255,255,.18); border-radius: 20px; padding: 3px 11px; font-size: 11px; font-weight: 500; backdrop-filter: blur(4px); }
.mem-count { background: rgba(255,255,255,.22); border-radius: 20px; padding: 4px 14px; font-size: 13px; font-weight: 600; white-space: nowrap; }

/* 聊天区域 */
.chat-card { background: #fff; border-radius: var(--radius); box-shadow: var(--shadow); overflow: hidden; margin-bottom: 10px; }
.chatbot-message.user > .message-wrap { background: var(--primary) !important; color: #fff !important; border-radius: 18px 18px 4px 18px !important; }
.chatbot-message.assistant > .message-wrap { background: var(--gray-100) !important; color: var(--gray-900) !important; border-radius: 18px 18px 18px 4px !important; }

/* 输入区 */
.input-card { background: #fff; border-radius: var(--radius); box-shadow: var(--shadow); padding: 10px 14px; margin-bottom: 10px; display: flex; gap: 8px; align-items: center; }
.input-card textarea { border: none !important; background: transparent !important; padding: 8px 0 !important; font-size: 14px !important; resize: none !important; box-shadow: none !important; outline: none !important; }
.input-card textarea:focus { box-shadow: none !important; }
.send-btn { background: var(--primary) !important; border: none !important; border-radius: 10px !important; height: 42px !important; min-width: 76px !important; font-weight: 600 !important; transition: all .2s !important; cursor: pointer !important; }
.send-btn:hover { background: var(--primary-hover) !important; transform: translateY(-1px); box-shadow: 0 4px 12px rgba(99,102,241,.3); }
.send-btn:disabled { opacity: .5 !important; cursor: not-allowed !important; transform: none !important; box-shadow: none !important; }

/* 状态栏 */
.status-bar { font-size: 12px; color: var(--gray-600); min-height: 22px; padding: 0 4px 8px; display: flex; align-items: center; gap: 6px; }
.status-dot { display: inline-block; width: 6px; height: 6px; border-radius: 50%; background: #22c55e; }
.status-dot.thinking { background: #f59e0b; animation: pulse 1s infinite; }
@keyframes pulse { 0%,100%{opacity:1;} 50%{opacity:.4;} }

/* 管理面板 */
.mgr-card { background: #fff; border-radius: var(--radius); box-shadow: var(--shadow); overflow: hidden; }
.mgr-card label { font-weight: 600 !important; color: var(--gray-800) !important; }
.memory-box { border-left: 3px solid var(--primary); padding: 12px 16px; margin: 8px 0; border-radius: 0 8px 8px 0; background: var(--primary-bg); font-size: 13px; line-height: 1.7; white-space: pre-wrap; color: var(--gray-800); max-height: 260px; overflow-y: auto; }
.clear-long-btn { background: #ef4444 !important; color: #fff !important; border: none !important; border-radius: 8px !important; }
.clear-long-btn:hover { background: #dc2626 !important; }
footer, #footer { display: none !important; }

/* 流式打字光标 */
.typing-cursor::after { content: "|"; animation: blink .8s infinite; color: var(--primary); font-weight: 700; }
@keyframes blink { 0%,100%{opacity:1;} 50%{opacity:0;} }

@media (max-width:640px) {
  .gradio-container { padding: 8px 6px 0 !important; }
  .app-header { padding: 16px 18px; border-radius: 12px; flex-wrap: wrap; gap: 8px; }
  .app-header h1 { font-size: 17px; }
}
"""


def build_app():
    with gr.Blocks(title="AI 对话助手", fill_height=False) as demo:
        # ========== 顶部标题 ==========
        gr.HTML(f"""
        <div class="app-header">
          <div>
            <h1>AI 对话助手</h1>
            <div class="sub">
              <span class="app-badge">&#x1F9E0; 短期记忆</span>
              <span class="app-badge" style="margin-left:6px;">&#x1F4C1; 长期记忆</span>
            </div>
          </div>
          <div class="mem-count" id="mem-count-header">&#x1F4BE; <span id="mem-count-value">{memory_count()}</span> 条记忆</div>
        </div>
        """)

        # ========== 聊天区域 ==========
        with gr.Column(elem_classes="chat-card"):
            chatbot = gr.Chatbot(height=420, layout="bubble", show_label=False, container=False, avatar_images=(None, None))

        # ========== 输入区域 ==========
        with gr.Column(elem_classes="input-card"):
            with gr.Row():
                msg = gr.Textbox(label=False, placeholder="输入你的问题，按 Enter 发送...", scale=8, container=False, show_label=False)
                send_btn = gr.Button("发送", variant="primary", scale=1, min_width=76, elem_classes="send-btn")

        # ========== 状态栏 ==========
        status = gr.HTML('<div class="status-bar"><span class="status-dot"></span> 就绪</div>')

        # ========== 管理记忆 ==========
        with gr.Column(elem_classes="mgr-card"):
            with gr.Accordion("管理记忆", open=False):
                with gr.Row():
                    clear_btn = gr.Button("清除短期记忆", size="sm", min_width=120)
                    refresh_btn = gr.Button("刷新长期记忆列表", size="sm", min_width=160)
                memory_display = gr.Markdown("*点击「刷新长期记忆列表」查看已存储的记忆。*", elem_classes="memory-box")
                with gr.Row():
                    confirm_clear_long = gr.Checkbox(label="确认要清除全部长期记忆（不可恢复）", scale=2)
                    clear_long_btn = gr.Button("清除全部长期记忆", variant="stop", scale=1, min_width=160, interactive=False, elem_classes="clear-long-btn")
                confirm_clear_long.change(lambda c: gr.update(interactive=c), confirm_clear_long, clear_long_btn)

        # ========== 事件绑定 ==========

        def chat_fn(message, history):
            if not message.strip():
                return "", history, '<div class="status-bar"><span class="status-dot"></span> 就绪</div>'

            history.append({"role": "user", "content": message})
            yield "", history, '<div class="status-bar"><span class="status-dot thinking"></span> 思考中...</div>'

            agent = get_agent()
            history.append({"role": "assistant", "content": ""})

            try:
                for token in agent.chat_stream(message):
                    history[-1]["content"] += token
                    yield "", history, '<div class="status-bar"><span class="status-dot thinking"></span> 生成中...</div>'
            except Exception as e:
                history[-1]["content"] += f"\n\n**错误**：{e}"
                yield "", history, '<div class="status-bar"><span class="status-dot"></span> 就绪</div>'
                return

            yield "", history, '<div class="status-bar"><span class="status-dot"></span> 就绪 | <span style="color:#6366f1;">已记住</span></div>'

        msg.submit(chat_fn, [msg, chatbot], [msg, chatbot, status])
        send_btn.click(chat_fn, [msg, chatbot], [msg, chatbot, status])
        clear_btn.click(lambda: ("短期记忆已清空。", None, None), outputs=[msg, chatbot, status])
        refresh_btn.click(load_memory_list, outputs=[memory_display])
        clear_long_btn.click(clear_long_memory, outputs=[memory_display]).then(
            lambda: (False, gr.update(interactive=False)),
            outputs=[confirm_clear_long, clear_long_btn],
        )

    return demo


def clear_long_memory():
    try:
        get_agent().long_term.clear_all()
        return "长期记忆已全部清除。"
    except Exception as e:
        return f"清除失败：{e}"


def main():
    if not DASHSCOPE_API_KEY:
        print("=" * 50)
        print("  错误：未设置 DASHSCOPE_API_KEY")
        print("  请编辑 .env 文件填入你的 API Key")
        print("=" * 50)
        return
    print("正在初始化 AI 对话助手...")
    try:
        get_agent()
    except Exception as e:
        print(f"初始化失败：{e}")
        return
    print("启动 Web 界面...")
    build_app().launch(server_name="127.0.0.1", server_port=7860, share=False, css=CSS)


if __name__ == "__main__":
    main()
