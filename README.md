# RAG 知识问答

> 一个会“先查资料，再开口”的小助手。

这是我做的一个小项目：让大模型“先查资料，再开口”。丢给它一个 PDF 或 Word，它自动切块、建索引；提问时先翻问题专区（试卷、题库），再翻知识库，回答只认资料里的内容，还标上 `[Q1]`、`[S3]` 这样的出处。资料里没有，就直接说不知道。

它拥有上下文能力：上一句聊“五位一体”，下一句只问“具体内容”，它会自动补全再答；如果遇到模糊不清的问题，选择追问，直至问题清晰。

左边选资料、传文件，右边直接聊天，配了一个简洁的网页界面。

RAG 实现部分为手写代码，后用 AI 参与优化润色，能独立跑通 RAG 全流程。

运行的话需要自备模型 API，将其填入 `.env`（两个，一个向量模型，一个对话模型），输入大文件时请注意 token 消耗。

**流程一览：① 问题专区优先 → ② 知识库补充 → ③ 带引用作答**

---

## 目录结构

```
D:\frist_rag\
├── .env                    # 对话模型配置（DeepSeek，LLM_MODEL=deepseek-flash）
├── qwen.env                # 向量模型配置（qwen3.7-text-embedding-flash）
├── qwen1.env               # 备用 env（复制自原项目）
├── .venv\                  # Python 虚拟环境（从原项目复制，可独立运行）
├── frist_rag.py            # 核心：读取/切块/向量化/检索/生成（命令行入口）
├── frist_rag_web.py        # 轻量 Web 后端（FastAPI）
├── frist_rag_web.html      # Web 前端页面（原生单文件）
├── frist_rag_gradio.py     # Gradio 界面（备用入口）
├── start_web.bat           # 双击启动 Web 前端
└── data\
    ├── eval_cases.json     # 评测用例数据
    ├── repository\         # 知识库：源文件 + 向量缓存
    │   ├── PyTorch深度学习实战(伊莱史蒂文斯) .pdf
    │   ├── PyTorch深度学习实战(伊莱史蒂文斯)_vectors.json
    │   ├── 习思想教材.pdf
    │   ├── 习思想教材.json
    │   └── 习思想教材_vectors.json
    └── question\         # 问题专区（默认启用，优先检索）：试卷/题库 + 向量缓存
        ├── 习概模拟试卷.txt
        ├── 习概模拟试卷_vectors.json
        ├── 习概简答题库.txt
        └── 习概简答题库_vectors.json
```

## 启动方式

```bash
cd /d D:\frist_rag

# Web 前端（推荐，默认 http://127.0.0.1:7860/）
.venv\Scripts\python.exe frist_rag_web.py --port 7860

# 命令行问答
.venv\Scripts\python.exe frist_rag.py

# 原 Gradio 界面（备用）
.venv\Scripts\python.exe frist_rag_gradio.py --no-browser --port 7860
```

Windows 下也可以直接双击 `start_web.bat`。
