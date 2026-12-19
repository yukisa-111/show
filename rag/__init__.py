"""frist_rag 的可导入 RAG 包。

常用入口：
    import rag
    rag.get_model("deepseek-flash")
    rag.run_agent(...)

或按模块导入：
    from rag.documents import extract_text, chunk_text
    from rag.store import get_model, load_file_index
    from rag.agent import run_agent
"""

from .agent import (
    AGENT_TOOLS,
    AGENT_TOOL_WHITELIST,
    _dedupe_hits,
    _execute_agent_tool,
    run_agent,
)
from .cli import choose_knowledge_file, main
from .config import (
    CHUNK_MAX_CHARS,
    CHUNK_OVERLAP,
    CONTEXT_TURNS,
    DATA_DIR,
    DOCX_SUFFIXES,
    EMBED_BATCH_INTERVAL,
    EMBED_MAX_BATCH_SIZE,
    EMBED_RETRY_ATTEMPTS,
    EMBED_RETRY_BASE_DELAY,
    EMBED_RETRY_MAX_DELAY,
    LONG_TEXT_THRESHOLD,
    PDF_SUFFIXES,
    QUESTION_ZONE_DIR,
    QUESTION_ZONE_THRESHOLD,
    QUESTION_ZONE_TOP_K,
    REPOSITORY_DIR,
    ROOT_DIR,
    SENTENCES_PER_CHUNK,
    SIMILARITY_THRESHOLD,
    SUPPORTED_SUFFIXES,
    TEXT_SUFFIXES,
    TOP_K,
    WORD_NS,
)
from .conversation import (
    _format_history,
    _looks_anaphoric,
    _message_text,
    resolve_question,
)
from .documents import (
    chunk_pages,
    chunk_text,
    extract_pages,
    extract_text,
    mathscore,
    pages_to_text,
    read_docx_text,
    read_pdf_pages,
    read_plain_text,
    split_exam_chunks,
    split_long_text,
    split_qa_chunks,
)
from .store import (
    _cache_payload,
    _classify_embed_failure,
    _embed_batch,
    _read_fresh_cache,
    _write_json_file,
    build_or_load_index,
    build_question_zone_index,
    cache_path_for,
    chunk_question_text,
    cosine,
    embed_question,
    embed_texts,
    get_model,
    list_knowledge_files,
    list_question_zone_files,
    load_file_index,
    model,
    score_index,
)
from .tools import Tools, sum_scores

__version__ = "0.1.0"

__all__ = [
    "ROOT_DIR", "DATA_DIR", "REPOSITORY_DIR", "QUESTION_ZONE_DIR",
    "QUESTION_ZONE_TOP_K", "QUESTION_ZONE_THRESHOLD", "CONTEXT_TURNS",
    "SENTENCES_PER_CHUNK", "LONG_TEXT_THRESHOLD", "CHUNK_MAX_CHARS", "CHUNK_OVERLAP",
    "TOP_K", "SIMILARITY_THRESHOLD",
    "EMBED_MAX_BATCH_SIZE", "EMBED_BATCH_INTERVAL", "EMBED_RETRY_ATTEMPTS",
    "EMBED_RETRY_BASE_DELAY", "EMBED_RETRY_MAX_DELAY",
    "TEXT_SUFFIXES", "DOCX_SUFFIXES", "PDF_SUFFIXES", "SUPPORTED_SUFFIXES", "WORD_NS",
    "read_plain_text", "read_docx_text", "read_pdf_pages", "pages_to_text",
    "extract_pages", "extract_text", "split_long_text", "split_qa_chunks",
    "split_exam_chunks", "chunk_pages", "chunk_text", "mathscore",
    "cache_path_for", "list_question_zone_files", "chunk_question_text",
    "build_question_zone_index", "model", "embed_texts", "get_model", "cosine",
    "build_or_load_index", "load_file_index", "embed_question", "score_index",
    "Tools", "sum_scores", "resolve_question",
    "AGENT_TOOL_WHITELIST", "AGENT_TOOLS", "run_agent",
    "list_knowledge_files", "choose_knowledge_file", "main",
]
