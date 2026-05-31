"""
短期记忆模块
功能：管理当前对话会话的多轮上下文，保证对话连贯不丢失
"""
from typing import List, Dict

from config import MAX_SHORT_TERM_ROUNDS


class ShortTermMemory:
    """短期记忆类：保存本次对话的所有问答记录"""

    def __init__(self, max_rounds: int = None):
        """
        初始化短期记忆
        :param max_rounds: 最多保留的对话轮数（超过时自动丢弃最早的记录）
        """
        self.max_rounds = max_rounds or MAX_SHORT_TERM_ROUNDS
        # 消息列表，格式: [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]
        self.messages: List[Dict[str, str]] = []

    def add_message(self, role: str, content: str):
        """
        添加一条对话消息
        :param role: 消息角色，"user" 或 "assistant"
        :param content: 消息文本内容
        """
        self.messages.append({"role": role, "content": content})
        # 超出最大轮数时，丢弃最早的消息（乘 2 是因为一轮包含 user + assistant 两条）
        if len(self.messages) > self.max_rounds * 2:
            self.messages = self.messages[-(self.max_rounds * 2):]

    def get_context(self) -> str:
        """
        获取格式化的对话历史文本，用于拼入提示词
        :return: 多行文本，每行格式为 "用户：xxx" 或 "助手：xxx"
        """
        lines = []
        for msg in self.messages:
            prefix = "用户：" if msg["role"] == "user" else "助手："
            lines.append(f"{prefix}{msg['content']}")
        return "\n".join(lines)

    def clear(self):
        """清空短期记忆"""
        self.messages = []
