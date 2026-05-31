# Memory Assistant - AI 对话助手（带记忆功能）

基于阿里云百炼通义千问 API 的智能对话助手，支持**短期记忆**（多轮对话连贯）和**长期记忆**（用户偏好持久化存储，重启不丢失）。

提供 **命令行** 和 **Web 界面** 两种交互方式。

---

## 快速开始

```bash
# 1. 安装依赖
pip install python-dotenv langchain==0.2.17 langchain-core==0.2.43 \
            langchain-dashscope langchain-chroma==0.1.4 gradio

# 2. 配置 API Key
cp .env.example .env
# 编辑 .env 填入你的阿里云百炼 API Key

# 3. 启动
python3 app.py          # Web 界面（推荐）
python3 main.py         # 命令行界面
```

---

## 项目结构

```
.
├── app.py          # Gradio Web 界面（流式输出）
├── main.py         # 命令行交互入口
├── config.py       # 统一配置文件
├── short_term.py   # 短期记忆（当前会话上下文）
├── long_term.py    # 长期记忆（Chroma 向量库持久化）
├── agent.py        # 核心逻辑（串联记忆 + 调用大模型）
├── test_project.py # 单元测试（无需 API Key）
├── .env            # API Key 等敏感配置
└── chroma_memory/  # 向量数据库持久化目录（自动生成）
```

---

## Web 界面（app.py）

一键启动浏览器对话，界面美观、响应快：

```bash
python3 app.py
# 打开 http://127.0.0.1:7860
```

**特性：**

| 功能 | 说明 |
|---|---|
| **流式输出** | 大模型逐字生成，实时显示，无需等待完整回答 |
| **状态指示** | 思考中 → 生成中 → 已记住，一目了然 |
| **记忆管理** | 折叠面板查看 / 清除短期、长期记忆 |
| **打字光标** | 生成过程中闪烁光标，反馈清晰 |
| **响应式布局** | 桌面 / 移动端自适应 |

---

## 命令行界面（main.py）

```bash
python3 main.py
```

适用于终端环境或 SSH 远程使用。

---

## 功能说明

### 短期记忆
- 保存本次会话所有问答记录
- 超过 20 轮自动丢弃最早记录，防止超长上下文

### 长期记忆
- 自动从对话中提取用户偏好、习惯、关键信息
- 存储到本地 Chroma 向量库（`chroma_memory/` 目录）
- 每次提问**双重检索**：主问题 + 个人信息专用查询，确保名字等不被偏好词淹没
- 退出后重新启动，记忆仍然存在

### 异常处理
- API Key 错误 / 网络超时 / 连接失败 → 中文错误提示
- 向量库读写异常 → 捕获并提示，不中断对话

---

## 配置项

编辑 `.env` 文件：

```ini
DASHSCOPE_API_KEY=你的阿里云百炼API Key
LLM_MODEL=qwen-turbo              # 模型：qwen-turbo / qwen-plus / qwen-max
EMBEDDING_MODEL=text-embedding-v1 # 文本嵌入模型
LLM_TEMPERATURE=0.8               # 生成随机性（0-1）
LLM_TOP_P=0.9                     # 核采样参数
```

---

## 对话示例

```
你：你好，我叫小红，我喜欢打篮球
助手：你好小红！打篮球是个很酷的爱好，你平时打什么位置？

你：你知道我是谁吗，我喜欢什么运动？
助手：当然知道！你叫小红，喜欢打篮球。

你：exit
再见！
```

重新启动后：

```
你：你还记得我吗？
助手：记得呀！你是小红，喜欢打篮球。
```

---

## 测试

```bash
python3 test_project.py
```

19 个测试覆盖短期记忆、配置加载、长期记忆、Agent 核心流程、异常处理、Web 界面构建，全部 mock 无需真实 API Key。

---

## 环境要求

- Python 3.10+
- 阿里云百炼 API Key（[免费开通](https://bailian.console.aliyun.com/)）
