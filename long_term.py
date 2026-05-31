"""
长期记忆模块
功能：
1. 将用户偏好、习惯、关键信息持久化到本地 Chroma 向量库
2. 每次对话前检索相关历史记忆，实现跨会话记忆
3. 重启程序后数据不丢失
"""
from typing import List, Optional

from langchain_dashscope import DashScopeEmbeddings
from langchain_chroma import Chroma

from config import (
    DASHSCOPE_API_KEY,
    EMBEDDING_MODEL,
    CHROMA_PERSIST_DIR,
    LONG_TERM_TOP_K,
)


class LongTermMemory:
    """长期记忆类：通过向量数据库持久化存储和语义检索记忆"""

    def __init__(self):
        """
        初始化长期记忆模块
        自动连接（或首次创建）本地的 Chroma 向量数据库
        """
        # 1. 初始化文本嵌入模型：将文字转为向量，用于语义匹配
        self.embeddings = DashScopeEmbeddings(
            model=EMBEDDING_MODEL,
            dashscope_api_key=DASHSCOPE_API_KEY,
        )
        # 2. 连接或创建 Chroma 向量数据库
        #    persist_directory 指向本地文件夹，所有数据都会存到那里
        self.vector_store = Chroma(
            collection_name="long_term_memory",
            embedding_function=self.embeddings,
            persist_directory=CHROMA_PERSIST_DIR,
        )

    def add_memory(self, text: str, metadata: Optional[dict] = None):
        """
        添加一条记忆到向量库
        :param text: 记忆文本内容
        :param metadata: 附加信息，如 {"time": "2024-01-01"} 等
        """
        try:
            if metadata is None:
                metadata = {}
            self.vector_store.add_texts(texts=[text], metadatas=[metadata])
        except Exception as e:
            print(f"[长期记忆] 添加记忆失败：{e}")

    def add_memories(self, texts: List[str], metadata: Optional[dict] = None):
        """
        批量添加多条记忆（效率更高）
        :param texts: 记忆文本列表
        :param metadata: 附加信息，会应用到所有文本上
        """
        if not texts:
            return
        try:
            if metadata is None:
                metadata = {}
            metadatas = [metadata] * len(texts)
            self.vector_store.add_texts(texts=texts, metadatas=metadatas)
        except Exception as e:
            print(f"[长期记忆] 批量添加记忆失败：{e}")

    def clear_all(self):
        """清空所有长期记忆（保留向量库连接，不清除集合本身）"""
        try:
            all_ids = self.vector_store.get()["ids"]
            if all_ids:
                self.vector_store._collection.delete(all_ids)
        except Exception as e:
            print(f"[长期记忆] 清除失败：{e}")

    def search_memory(self, query: str, k: int = None) -> List[str]:
        """
        根据查询文本进行语义检索，找到最相关的历史记忆
        :param query: 查询文本（通常是用户当前输入的问题）
        :param k: 返回多少条最相关的记忆
        :return: 相关记忆的文本列表
        """
        if k is None:
            k = LONG_TERM_TOP_K
        try:
            # 语义搜索：即使关键词不完全匹配，也能找到相关记忆
            results = self.vector_store.similarity_search(query, k=k)
            return [doc.page_content for doc in results]
        except Exception as e:
            print(f"[长期记忆] 检索记忆失败：{e}")
            return []
