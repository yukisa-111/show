"""项目路径、检索参数与文件类型配置。"""

import os
from pathlib import Path

# 代码根目录（D:\frist_rag）：env 文件与 data 目录都在这里，而不是 rag 包内部
ROOT_DIR = Path(__file__).resolve().parent.parent
# 数据目录结构（可用环境变量 RAG_DATA_DIR 覆盖 data 位置）：
#   data/repository/  普通知识库文件 + 对应向量缓存
#   data/question/    问题专区试卷 / 题库 + 对应向量缓存
DATA_DIR = Path(os.environ.get("RAG_DATA_DIR") or (ROOT_DIR / "data")).expanduser()
REPOSITORY_DIR = DATA_DIR / "repository"
QUESTION_ZONE_DIR = DATA_DIR / "question"

# 问题专区：存放试卷 / 题库等文件的专属目录；默认启用，提问时先从该库检索，再结合所选知识库回答
QUESTION_ZONE_TOP_K = 3
QUESTION_ZONE_THRESHOLD = 0.50  # 与知识库同一阈值校准
CONTEXT_TURNS = 6  # 多轮问答解析追问时参考的最近消息条数（用户 + 助手）

SENTENCES_PER_CHUNK = 3
LONG_TEXT_THRESHOLD = 10_000   # 超过该字数按长文档方式切块（如整本 PDF）
CHUNK_MAX_CHARS = 400          # 长文档每块目标字数
CHUNK_OVERLAP = 80             # 相邻块重叠字数
TOP_K = 3
SIMILARITY_THRESHOLD = 0.50  # 实测校准：相关问题 Top-1 约 0.56~0.77，库外问题约 0.36~0.48

# embedding 限流控制（平台按分钟限流，容易返回 429 Throttling）
EMBED_MAX_BATCH_SIZE = 25      # 平台单次批量上限
EMBED_BATCH_INTERVAL = 0.5     # 每批之间的主动间隔（秒），降低触发限流概率
EMBED_RETRY_ATTEMPTS = 6       # 单批遇到 429 时的最大尝试次数
EMBED_RETRY_BASE_DELAY = 2.0   # 首次重试等待秒数，之后指数退避：2/4/8/16/32
EMBED_RETRY_MAX_DELAY = 60.0   # 单次等待上限

TEXT_SUFFIXES = {".txt", ".md", ".markdown"}
DOCX_SUFFIXES = {".docx"}
PDF_SUFFIXES = {".pdf"}
SUPPORTED_SUFFIXES = TEXT_SUFFIXES | DOCX_SUFFIXES | PDF_SUFFIXES
WORD_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
