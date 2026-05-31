"""
配置文件
集中管理所有配置项，方便修改和维护

配置加载优先级（高 -> 低）：
  1. 系统环境变量（export DASHSCOPE_API_KEY=xxx）
  2. .env 文件（项目根目录下的 .env 文件）
"""
import os

from dotenv import load_dotenv

# 加载 .env 文件（如果存在），不会覆盖系统已有的环境变量
load_dotenv()

# ========== 阿里云百炼 API 配置 ==========
# 从 .env 文件或系统环境变量读取，禁止硬编码在代码中
DASHSCOPE_API_KEY = os.getenv("DASHSCOPE_API_KEY", "")

# 通义千问大模型名称
# qwen-turbo: 快速响应，适合日常对话
# qwen-plus: 平衡速度与效果
# qwen-max: 效果最好，但速度较慢
LLM_MODEL = os.getenv("LLM_MODEL", "qwen-turbo")

# 文本嵌入模型（将文字转化为向量，用于语义检索）
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-v1")

# ========== 大模型生成参数 ==========
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.8"))
LLM_TOP_P = float(os.getenv("LLM_TOP_P", "0.9"))

# ========== 记忆模块配置 ==========
# 向量数据库持久化目录（程序重启后数据不丢失）
CHROMA_PERSIST_DIR = "chroma_memory"

# 短期记忆最多保留的对话轮数
MAX_SHORT_TERM_ROUNDS = 20

# 每次检索时返回的相关长期记忆数量
LONG_TERM_TOP_K = 5

# ========== 提示词模板 ==========

# 主对话提示词
# {memory_context}: 从向量库检索到的用户历史记忆
# {conversation_history}: 当前会话的对话历史
# {user_input}: 用户当前输入
SYSTEM_PROMPT = """你是一个友好的 AI 对话助手。请用自然、亲切的语气回答问题，让用户感到舒适。

参考信息（用户的历史记忆）：
{memory_context}

对话历史：
{conversation_history}

用户：{user_input}
助手："""

# 记忆提取提示词
# 每轮对话后调用，从中提取值得长期记忆的信息
MEMORY_EXTRACTION_PROMPT = """请从下面的对话中，提取关于用户的个人偏好、习惯、关键事实信息。
只提取明确提到的信息，不要猜测和推断。
如果没有任何值得记忆的信息，请回复"无"。

对话：
用户：{user_input}
助手：{assistant_response}

提取的信息（每条一行，用短横线开头）："""
