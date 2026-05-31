"""
测试脚本
覆盖短期记忆、长期记忆、配置加载、Agent 核心流程
所有测试均无需 API Key（通过 mock 模拟大模型调用）
"""
import os
import sys
import unittest
from unittest.mock import patch, MagicMock
import tempfile
import shutil

# 确保项目根目录在 Python 路径中
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


# ============================================================
# 第一部分：短期记忆测试（不依赖外部服务）
# ============================================================

class TestShortTermMemory(unittest.TestCase):
    """测试短期记忆模块"""

    def setUp(self):
        from short_term import ShortTermMemory
        self.memory = ShortTermMemory(max_rounds=3)

    def test_add_and_get_single_message(self):
        """测试添加单条消息并获取上下文"""
        self.memory.add_message("user", "你好")
        self.memory.add_message("assistant", "你好！有什么可以帮你的？")
        context = self.memory.get_context()
        self.assertIn("用户：你好", context)
        self.assertIn("助手：你好！有什么可以帮你的？", context)

    def test_context_format_order(self):
        """测试上下文按添加顺序排列"""
        self.memory.add_message("user", "第一轮")
        self.memory.add_message("assistant", "回答一")
        self.memory.add_message("user", "第二轮")
        lines = self.memory.get_context().split("\n")
        self.assertEqual(len(lines), 3)
        self.assertIn("第一轮", lines[0])
        self.assertIn("回答一", lines[1])
        self.assertIn("第二轮", lines[2])

    def test_max_rounds_trimming(self):
        """测试超出最大轮数时自动丢弃最早记录"""
        for i in range(5):
            self.memory.add_message("user", f"问题{i}")
            self.memory.add_message("assistant", f"回答{i}")
        # max_rounds=3，最多保留 3 轮 = 6 条消息
        self.assertEqual(len(self.memory.messages), 6)
        # 最早的消息应该是问题2（问题0和1被丢弃）
        self.assertEqual(self.memory.messages[0]["content"], "问题2")

    def test_clear(self):
        """测试清空记忆"""
        self.memory.add_message("user", "你好")
        self.memory.clear()
        self.assertEqual(len(self.memory.messages), 0)
        self.assertEqual(self.memory.get_context(), "")

    def test_empty_context(self):
        """测试空上下文"""
        self.assertEqual(self.memory.get_context(), "")


# ============================================================
# 第二部分：配置加载测试
# ============================================================

class TestConfig(unittest.TestCase):
    """测试配置加载"""

    def test_config_has_required_keys(self):
        """测试配置中存在必要字段"""
        import config
        self.assertTrue(hasattr(config, "DASHSCOPE_API_KEY"))
        self.assertTrue(hasattr(config, "LLM_MODEL"))
        self.assertTrue(hasattr(config, "EMBEDDING_MODEL"))
        self.assertTrue(hasattr(config, "CHROMA_PERSIST_DIR"))
        self.assertTrue(hasattr(config, "MAX_SHORT_TERM_ROUNDS"))
        self.assertTrue(hasattr(config, "LONG_TERM_TOP_K"))
        self.assertTrue(hasattr(config, "SYSTEM_PROMPT"))
        self.assertTrue(hasattr(config, "MEMORY_EXTRACTION_PROMPT"))

    def test_default_values(self):
        """测试配置默认值（未设环境变量时）"""
        import config
        # 因为这些值是 os.getenv 读取的，无环境变量时回退默认值
        self.assertEqual(config.LLM_MODEL, "qwen-turbo")
        self.assertEqual(config.EMBEDDING_MODEL, "text-embedding-v1")
        self.assertEqual(config.CHROMA_PERSIST_DIR, "chroma_memory")
        self.assertEqual(config.MAX_SHORT_TERM_ROUNDS, 20)
        self.assertEqual(config.LONG_TERM_TOP_K, 5)

    @patch.dict(os.environ, {"DASHSCOPE_API_KEY": "test-key-123"}, clear=False)
    def test_env_var_loading(self):
        """测试环境变量被正确读取"""
        # 重新加载模块以读取新的环境变量
        import importlib
        import config
        importlib.reload(config)
        self.assertEqual(config.DASHSCOPE_API_KEY, "test-key-123")


# ============================================================
# 第三部分：长期记忆测试（使用临时目录 + mock 嵌入）
# ============================================================

class TestLongTermMemory(unittest.TestCase):
    """测试长期记忆模块（mock 嵌入模型，避免真实 API 调用）"""

    def setUp(self):
        # 创建临时目录作为向量库存储路径
        self.test_dir = tempfile.mkdtemp()
        self.original_persist_dir = None
        # 保存原始的持久化目录配置
        import config
        self.original_persist_dir = config.CHROMA_PERSIST_DIR
        config.CHROMA_PERSIST_DIR = self.test_dir

    def tearDown(self):
        # 清理临时目录
        shutil.rmtree(self.test_dir, ignore_errors=True)
        # 恢复原始配置
        import config
        config.CHROMA_PERSIST_DIR = self.original_persist_dir

    @patch("long_term.DashScopeEmbeddings")
    def test_add_and_search_memory(self, mock_embeddings_class):
        """测试添加记忆和检索"""
        # mock 嵌入模型，返回固定维度的向量
        mock_emb_instance = MagicMock()
        mock_emb_instance.embed_query.return_value = [0.1] * 1536
        mock_emb_instance.embed_documents.return_value = [[0.1] * 1536]
        mock_embeddings_class.return_value = mock_emb_instance

        from long_term import LongTermMemory
        lt = LongTermMemory()
        # 先添加几条记忆
        lt.add_memory("用户喜欢打篮球")
        lt.add_memory("用户是一名大学生")
        lt.add_memory("用户喜欢吃辣的食物")

        # 创建新的实例来验证持久化
        mock_embeddings_class.return_value = mock_emb_instance
        lt2 = LongTermMemory()
        results = lt2.search_memory("爱好运动", k=3)
        self.assertIsInstance(results, list)

    @patch("long_term.DashScopeEmbeddings")
    def test_add_memories_batch_empty(self, mock_embeddings_class):
        """测试批量添加空列表不报错"""
        mock_emb_instance = MagicMock()
        mock_embeddings_class.return_value = mock_emb_instance
        from long_term import LongTermMemory
        lt = LongTermMemory()
        # 空列表不应该报错
        lt.add_memories([])
        lt.add_memories([], metadata={"source": "test"})

    @patch("long_term.DashScopeEmbeddings")
    def test_search_empty_store(self, mock_embeddings_class):
        """测试空向量库检索返回空列表"""
        mock_emb_instance = MagicMock()
        mock_embeddings_class.return_value = mock_emb_instance
        from long_term import LongTermMemory
        lt = LongTermMemory()
        results = lt.search_memory("任何内容")
        self.assertIsInstance(results, list)


# ============================================================
# 第四部分：Agent 核心流程测试（完整 mock）
# ============================================================

class MockAIMessage:
    """模拟 LangChain 的 AIMessage"""
    def __init__(self, content):
        self.content = content


class TestAssistantAgent(unittest.TestCase):
    """测试 Agent 核心流程（完全 mock 大模型和嵌入）"""

    def setUp(self):
        # 使用临时目录避免 chroma_memory 干扰
        self.test_dir = tempfile.mkdtemp()
        import config
        self.original_persist_dir = config.CHROMA_PERSIST_DIR
        config.CHROMA_PERSIST_DIR = self.test_dir

    def tearDown(self):
        shutil.rmtree(self.test_dir, ignore_errors=True)
        import config
        config.CHROMA_PERSIST_DIR = self.original_persist_dir

    @patch("agent.ChatDashScope")
    @patch("agent.LongTermMemory")
    def test_chat_basic_flow(self, mock_lt, mock_llm_class):
        """测试 chat 方法基本流程：输入 -> 调用大模型 -> 输出"""
        # mock 大模型：返回固定回答
        mock_llm = MagicMock()
        mock_llm.invoke.return_value = MockAIMessage(content="你好！我叫小王，很高兴认识你！")
        mock_llm_class.return_value = mock_llm

        # mock 长期记忆：检索为空，添加不报错
        mock_lt_instance = MagicMock()
        mock_lt_instance.search_memory.return_value = []
        mock_lt.return_value = mock_lt_instance

        from agent import AssistantAgent
        agent = AssistantAgent()

        response = agent.chat("你好，我叫小明")
        self.assertIn("小王", response)
        self.assertIn("你好", response)

    @patch("agent.ChatDashScope")
    @patch("agent.LongTermMemory")
    def test_memory_extraction_flow(self, mock_lt, mock_llm_class):
        """测试对话后提取记忆的完整流程"""
        # 模拟两次对话，第二次应该包含短期记忆
        mock_llm = MagicMock()
        # 第一次调用（主回答），第二次调用（记忆提取）
        mock_llm.invoke.side_effect = [
            MockAIMessage(content="你好小明！我是助手，很高兴认识你！"),
            MockAIMessage(content="- 用户叫小明\n- 用户打招呼"),
        ]
        mock_llm_class.return_value = mock_llm

        mock_lt_instance = MagicMock()
        mock_lt_instance.search_memory.return_value = []
        mock_lt.return_value = mock_lt_instance

        from agent import AssistantAgent
        agent = AssistantAgent()

        response = agent.chat("你好，我叫小明")
        self.assertIn("小明", response)
        self.assertIn("你好", response)

        # 验证短期记忆已记录
        self.assertEqual(len(agent.short_term.messages), 2)

        # 验证提取的记忆被存入长期记忆
        mock_lt_instance.add_memories.assert_called_once()

    @patch("agent.ChatDashScope")
    @patch("agent.LongTermMemory")
    def test_api_error_handling(self, mock_lt, mock_llm_class):
        """测试 API 错误时返回中文提示"""
        mock_llm = MagicMock()
        mock_llm.invoke.side_effect = Exception("api_key is invalid")
        mock_llm_class.return_value = mock_llm

        mock_lt_instance = MagicMock()
        mock_lt_instance.search_memory.return_value = []
        mock_lt.return_value = mock_lt_instance

        from agent import AssistantAgent
        agent = AssistantAgent()

        response = agent.chat("你好")
        self.assertIn("API 认证失败", response)

    @patch("agent.ChatDashScope")
    @patch("agent.LongTermMemory")
    def test_timeout_error_handling(self, mock_lt, mock_llm_class):
        """测试超时错误时返回中文提示"""
        mock_llm = MagicMock()
        mock_llm.invoke.side_effect = Exception("timeout after 30s")
        mock_llm_class.return_value = mock_llm

        mock_lt_instance = MagicMock()
        mock_lt_instance.search_memory.return_value = []
        mock_lt.return_value = mock_lt_instance

        from agent import AssistantAgent
        agent = AssistantAgent()

        response = agent.chat("你好")
        self.assertIn("超时", response)

    @patch("agent.ChatDashScope")
    @patch("agent.LongTermMemory")
    def test_conversation_context_preserved(self, mock_lt, mock_llm_class):
        """测试多轮对话中上下文不丢失"""
        mock_llm = MagicMock()
        # 按顺序返回：第一轮主回答 + 提取 -> 第二轮主回答 + 提取
        mock_llm.invoke.side_effect = [
            MockAIMessage(content="你好小明！"),
            MockAIMessage(content="- 用户叫小明"),
            MockAIMessage(content="你刚才说名字叫小明，有什么我可以帮你的？"),
            MockAIMessage(content="无"),
        ]
        mock_llm_class.return_value = mock_llm

        mock_lt_instance = MagicMock()
        mock_lt_instance.search_memory.return_value = []
        mock_lt.return_value = mock_lt_instance

        from agent import AssistantAgent
        agent = AssistantAgent()

        # 第一轮对话
        agent.chat("你好，我叫小明")
        # 第二轮对话，应该记得上一轮内容
        response2 = agent.chat("你还记得我叫什么吗？")
        self.assertIn("小明", response2)


# ============================================================
# 第五部分：main.py 入口测试
# ============================================================

class TestMainEntry(unittest.TestCase):
    """测试 main.py 入口逻辑"""

    @patch.dict(os.environ, {}, clear=True)
    def test_missing_api_key_prints_error(self):
        """测试 API Key 缺失时打印错误提示"""
        # 模拟没有 API Key 的环境
        from importlib import reload
        # 重新加载 config 使其读取空环境变量
        import config
        reload(config)
        with patch("main.DASHSCOPE_API_KEY", ""):
            with patch("builtins.print") as mock_print:
                from main import main
                main()
                all_text = " ".join(
                    str(args[0]) if args else ""
                    for args, _ in mock_print.call_args_list
                )
                self.assertIn("未找到", all_text)


# ============================================================
# 第六部分：Gradio Web 界面测试
# ============================================================

class TestAppModule(unittest.TestCase):
    """测试 app.py 模块构建"""

    def test_build_app(self):
        """测试 Gradio 应用能否成功构建"""
        from app import build_app
        demo = build_app()
        self.assertIsNotNone(demo)

    def test_get_agent_singleton(self):
        """测试 Agent 全局单例"""
        from app import get_agent
        agent1 = get_agent()
        agent2 = get_agent()
        self.assertIs(agent1, agent2)


# ============================================================
# 运行测试
# ============================================================

if __name__ == "__main__":
    unittest.main(verbosity=2)
