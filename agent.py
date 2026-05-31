"""
主逻辑模块
功能：串联短期记忆 + 长期记忆 + 大模型调用，完成完整的 AI 对话流程

流程：
  用户提问
    -> 1. 从向量库检索相关长期记忆
    -> 2. 拼接提示词（系统指令 + 记忆 + 历史 + 当前问题）
    -> 3. 调用通义千问生成回答
    -> 4. 从对话中提取可记忆的信息，存入向量库
    -> 5. 更新短期记忆
    -> 返回回答
"""
from typing import List

from langchain_dashscope import ChatDashScope

from config import (
    DASHSCOPE_API_KEY,
    LLM_MODEL,
    LLM_TEMPERATURE,
    LLM_TOP_P,
    SYSTEM_PROMPT,
    MEMORY_EXTRACTION_PROMPT,
)
from short_term import ShortTermMemory
from long_term import LongTermMemory


class AssistantAgent:
    """AI 对话助手：协调记忆模块与大模型生成回答"""

    def __init__(self):
        """初始化助手：创建短期记忆、长期记忆、大模型客户端"""
        # 短期记忆：记录当前会话的对话历史
        self.short_term = ShortTermMemory()
        # 长期记忆：持久化存储用户偏好等信息
        self.long_term = LongTermMemory()
        # 阿里云百炼通义千问大模型
        self.llm = ChatDashScope(
            model=LLM_MODEL,
            dashscope_api_key=DASHSCOPE_API_KEY,
            temperature=LLM_TEMPERATURE,
            top_p=LLM_TOP_P,
        )

    def _extract_memories(self, user_input: str, assistant_response: str) -> List[str]:
        """
        从一轮对话中提取值得长期记忆的信息
        :param user_input: 用户本轮输入
        :param assistant_response: 助手本轮回答
        :return: 提取到的记忆文本列表，空列表表示无新记忆
        """
        try:
            # 构造记忆提取提示词
            prompt = MEMORY_EXTRACTION_PROMPT.format(
                user_input=user_input,
                assistant_response=assistant_response,
            )
            # 调用大模型提取
            result = self.llm.invoke(prompt)
            raw_text = result.content.strip()

            # 如果模型认为没有值得记忆的信息
            if raw_text == "无" or not raw_text:
                return []

            # 解析结果：按行分割，去掉每行开头的短横线和多余空白
            memories = []
            for line in raw_text.split("\n"):
                line = line.strip()
                # 去掉行首的短横线或数字序号
                line = line.lstrip("- ").lstrip("0123456789. ").strip()
                if line:
                    memories.append(line)
            return memories

        except Exception as e:
            print(f"[记忆提取] 提取记忆时出错：{e}")
            return []

    def _retrieve_memories(self, user_input: str) -> str:
        """检索长期记忆，返回格式化的记忆文本"""
        memories = self.long_term.search_memory(user_input)
        identity_memories = self.long_term.search_memory(
            "用户的个人身份 名字 年龄 职业 家乡", k=3,
        )
        seen = set()
        merged = []
        for m in memories + identity_memories:
            if m not in seen:
                seen.add(m)
                merged.append(m)
        return "\n".join(merged) if merged else "暂无历史记忆"

    def _build_prompt(self, user_input: str) -> str:
        """构造完整的提示词"""
        memory_context = self._retrieve_memories(user_input)
        return SYSTEM_PROMPT.format(
            memory_context=memory_context,
            conversation_history=self.short_term.get_context(),
            user_input=user_input,
        )

    def _save_after_chat(self, user_input: str, response_text: str):
        """对话后处理：提取记忆 + 更新短期记忆"""
        new_memories = self._extract_memories(user_input, response_text)
        if new_memories:
            self.long_term.add_memories(new_memories)
            print(f"[记忆] 本次记住了 {len(new_memories)} 条信息")
        self.short_term.add_message("user", user_input)
        self.short_term.add_message("assistant", response_text)

    def chat(self, user_input: str) -> str:
        """
        同步方法：处理用户输入，返回完整助手回答
        :param user_input: 用户输入的文本
        :return: 助手回答的文本
        """
        try:
            prompt = self._build_prompt(user_input)
            response = self.llm.invoke(prompt)
            response_text = response.content.strip()
            self._save_after_chat(user_input, response_text)
            return response_text
        except Exception as e:
            return self._format_error(e)

    def chat_stream(self, user_input: str):
        """
        流式方法：逐 token 产出回答文本，最后自动提取记忆
        用法: for token in agent.chat_stream("你好"): print(token, end="")
        :param user_input: 用户输入
        :yield: 回答文本的片段
        """
        try:
            prompt = self._build_prompt(user_input)
            response_text = ""
            for chunk in self.llm.stream(prompt):
                content = chunk.content if hasattr(chunk, "content") else str(chunk)
                response_text += content
                yield content
            response_text = response_text.strip()
            self._save_after_chat(user_input, response_text)
        except Exception as e:
            yield self._format_error(e)

    def _format_error(self, e: Exception) -> str:
        """将异常格式化为中文错误提示"""
        error_msg = f"处理请求时出错：{str(e)}"
        error_str = str(e).lower()
        if any(kw in error_str for kw in ("api_key", "unauthorized", "forbidden")):
            error_msg = "API 认证失败，请检查 DASHSCOPE_API_KEY 环境变量是否设置正确"
        elif any(kw in error_str for kw in ("timeout", "timed out")):
            error_msg = "请求超时，请检查网络连接后重试"
        elif any(kw in error_str for kw in ("connection", "network")):
            error_msg = "网络连接失败，请检查网络设置"
        return error_msg
