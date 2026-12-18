# 最小 RAG 知识问答（问题专区优先）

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

## 数据规则

- **知识库**：把 txt / md / docx / pdf 放到 `data\repository\`（或子目录），启动/加载时自动切块并生成 `*_vectors.json` 向量缓存到同目录。
- **问题专区**：把试卷 / 题库（`【问题】…【答案】…` 或带题号的试卷格式）放到 `data\question\`，或在 Web 页面里上传；向量缓存同样生成在 `data\question\`。提问时先检索问题专区（引用 `[Q#]`），再用所选知识库补充（引用 `[S#]`），默认启用。
- **缓存**：源文件未修改（大小 + 修改时间一致）时直接命中向量缓存，跳过文本提取和向量化；修改文件后自动重建。
- **多轮追问**：没有主语的问题（如“具体内容”）会结合上文改写后检索；没有上文或指代不明时先追问确认。
- **数据目录覆盖**：如需改 data 位置，可设置环境变量 `RAG_DATA_DIR`。
- **大文件说明**：`data\repository\习思想教材.pdf` 约 85MB，超出在线接口上传限制，未纳入 GitHub 仓库；本地使用请将该 PDF 放到 `data\repository\` 下（或在页面中上传），系统会自动切块并生成向量缓存。
- **环境变量**：`.env`、`qwen.env`、`qwen1.env` 含 API Key，已被 `.gitignore` 排除，请自行配置。
