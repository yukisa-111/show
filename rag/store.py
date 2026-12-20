"""模型配置、embedding、向量缓存与文件索引。"""

import json
import math
import os
import re
import time
from pathlib import Path

import dashscope
from dotenv import dotenv_values

from .config import (
    EMBED_BATCH_INTERVAL,
    EMBED_MAX_BATCH_SIZE,
    EMBED_RETRY_ATTEMPTS,
    EMBED_RETRY_BASE_DELAY,
    EMBED_RETRY_MAX_DELAY,
    QUESTION_ZONE_DIR,
    REPOSITORY_DIR,
    ROOT_DIR,
    SIMILARITY_THRESHOLD,
    SUPPORTED_SUFFIXES,
    TOP_K,
)
from .documents import chunk_text, extract_pages, pages_to_text

def cache_path_for(source: Path) -> Path:
    """向量缓存与源文件按分类存放：问题专区文件 → data/question/，知识库文件 → data/repository/。"""
    safe = re.sub(r'[\\/:*?"<>|]', "_", source.stem)
    safe = re.sub(r"\s+", "_", safe).strip("_")
    if _is_in_question_zone(source):
        return QUESTION_ZONE_DIR / f"{safe}_vectors.json"
    return REPOSITORY_DIR / f"{safe}_vectors.json"


def _is_in_question_zone(path: Path) -> bool:
    """判断文件是否位于问题专区目录内（问题专区单独建库，不作为普通知识库选项）。"""
    try:
        path.resolve().relative_to(QUESTION_ZONE_DIR.resolve())
        return True
    except ValueError:
        return False


def list_question_zone_files() -> list[Path]:
    """列出问题专区目录下可读的 txt/md/docx/pdf 文件（按文件名排序）。"""
    if not QUESTION_ZONE_DIR.exists():
        return []
    files = [
        p for p in QUESTION_ZONE_DIR.rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES and not p.name.startswith(".")
    ]
    return sorted(files, key=lambda p: p.relative_to(QUESTION_ZONE_DIR).as_posix().lower())


def chunk_question_text(text: str, pages: list[tuple[int | None, str]]) -> list[dict]:
    """问题专区切块：优先按【问题】问答对 / 试卷题号逐题切块，都不匹配时回退普通切块。"""
    if len(text) <= LONG_TEXT_THRESHOLD:
        qa_chunks = split_qa_chunks(text)
        if qa_chunks is not None:
            return qa_chunks
        exam_chunks = split_exam_chunks(text)
        if exam_chunks is not None:
            return exam_chunks
    return chunk_text(text, pages)


def build_question_zone_index(embed_model: "model", files: list[Path] | None = None) -> list[dict]:
    """把问题专区目录下所有文件建成一个联合索引（每个文件仍复用各自的向量缓存）。

    返回条目带 "source" 字段（来源文件名），编号统一重排为 Q1、Q2… 便于回答时优先引用 [Q#]。
    """
    zone_files = list_question_zone_files() if files is None else list(files)
    zone_index: list[dict] = []
    for file in zone_files:
        try:
            indexed, _ = load_file_index(embed_model, file, chunker=chunk_question_text)
        except Exception as exc:
            raise RuntimeError(f"问题专区文件 {file.name} 加载或向量化失败: {exc}") from exc
        for item in indexed:
            zone_index.append({**item, "source": file.name})
    return [
        {
            "id": f"Q{idx}",
            "text": item["text"],
            "page": item.get("page"),
            "source": item.get("source"),
            "embedding": item["embedding"],
        }
        for idx, item in enumerate(zone_index, start=1)
    ]


class model:
    def __init__(self, model_name: str, model_api: str, model_key: str):
        self.model_name = model_name
        self.model_api = model_api
        self.model_key = model_key

    def __str__(self):
        masked = f"{self.model_key[:4]}****" if self.model_key else ""
        return f"name: {self.model_name}, api: {self.model_api}, key: {masked}"


def _classify_embed_failure(resp) -> tuple[str, str]:
    """把 embedding 响应失败分类：retry(429/限流，可重试)、quota(额度用尽，重试无用)、fatal(其他)。"""
    status = getattr(resp, "status_code", None)
    code = str(getattr(resp, "code", "") or "")
    message = str(getattr(resp, "message", "") or "")
    text = f"{code} {message}"
    if status == 429 or "Throttling" in text or "RateLimit" in text or "rate limit" in text.lower():
        return "retry", f"触发限流 {status} {code} {message}".strip()
    if status == 403 and ("FreeTierOnly" in text or "AllocationQuota" in text or "quota" in text.lower()):
        return "quota", f"免费额度已用尽 {status} {code} {message}".strip()
    return "fatal", f"embedding 失败: {status} {code} {message}".strip()


def _embed_batch(model: "model", batch: list[str]) -> list[list[float]]:
    """发送一次已分好批（<= EMBED_MAX_BATCH_SIZE 条）的 embedding 请求；遇到 429 指数退避重试。"""
    if not batch:
        return []
    if any(not isinstance(t, str) or not t.strip() for t in batch):
        raise ValueError("批量里存在空字符串或非字符串")

    dashscope.api_key = model.model_key
    dashscope.base_http_api_url = model.model_api

    last_detail = ""
    for attempt in range(1, EMBED_RETRY_ATTEMPTS + 1):
        try:
            resp = dashscope.TextEmbedding.call(model=model.model_name, input=batch)
        except Exception as exc:  # 网络超时等异常也按可重试处理
            msg = f"{type(exc).__name__}: {exc}"
            resp = None
            if any(k in msg.lower() for k in ("timeout", "timed out", "connection", "429", "throttl")):
                kind, detail = "retry", f"请求异常 {msg[:150]}"
            else:
                raise

        if resp is not None:
            if resp.status_code == 200:
                items = sorted(resp.output["embeddings"], key=lambda x: x["index"])
                if len(items) != len(batch):
                    raise RuntimeError(f"返回条数不一致: 发送 {len(batch)}，收到 {len(items)}")
                return [item["embedding"] for item in items]
            kind, detail = _classify_embed_failure(resp)

        if kind == "quota":
            raise RuntimeError(
                f"{detail}\n"
                "请等待免费额度重置，或在控制台开通付费额度后重跑；"
                "未完成的块已写入断点文件，重跑会自动续传。"
            )
        if kind == "fatal":
            raise RuntimeError(detail)

        last_detail = detail
        if attempt >= EMBED_RETRY_ATTEMPTS:
            break
        wait = min(EMBED_RETRY_BASE_DELAY * (2 ** (attempt - 1)), EMBED_RETRY_MAX_DELAY)
        print(f"⚠️ {detail}，{wait:.0f}s 后重试（第 {attempt}/{EMBED_RETRY_ATTEMPTS - 1} 次）", flush=True)
        time.sleep(wait)

    raise RuntimeError(
        f"{last_detail}\n已重试 {EMBED_RETRY_ATTEMPTS} 次仍失败；未完成的块已保留在断点文件中，重跑即可续传。"
    )


def embed_texts(model: "model", texts: list[str], batch_size: int = EMBED_MAX_BATCH_SIZE) -> list[list[float]]:
    """批量向量化；自动按 <=25 条分批（平台上限），批间节流，返回顺序与输入一致。"""
    if not texts:
        return []
    if model.model_name != "qwen3.7-text-embedding-flash":
        raise ValueError(f"不是 embedding 模型: {model.model_name}")
    if not 1 <= batch_size <= EMBED_MAX_BATCH_SIZE:
        raise ValueError(f"batch_size 必须在 1~{EMBED_MAX_BATCH_SIZE} 之间")

    vectors: list[list[float]] = []
    batches = [texts[i:i + batch_size] for i in range(0, len(texts), batch_size)]
    for idx, batch in enumerate(batches, start=1):
        vectors.extend(_embed_batch(model, batch))
        if idx < len(batches):
            time.sleep(EMBED_BATCH_INTERVAL)
    return vectors


def get_model(name: str) -> model:
    """按模型名读取对应 env 文件；不覆盖进程全局环境变量。"""
    env_map = {
        "qwen3.7-text-embedding-flash": ROOT_DIR / "qwen.env",
        "deepseek-flash": ROOT_DIR / ".env",
    }
    env_file = env_map.get(name)
    if env_file is None:
        raise ValueError(f"Unsupported model name: {name}")

    cfg = dotenv_values(env_file)
    model_name = (cfg.get("LLM_MODEL") or "").strip()
    model_api = (cfg.get("LLM_BASE_URL") or "").strip()
    model_key = (cfg.get("LLM_API_KEY") or "").strip()

    missing = [
        field
        for field, value in (("LLM_MODEL", model_name), ("LLM_BASE_URL", model_api), ("LLM_API_KEY", model_key))
        if not value
    ]
    if missing:
        raise RuntimeError(f"{env_file.name} 缺少配置: {', '.join(missing)}")
    if model_name != name:
        raise RuntimeError(f"{env_file.name} 的 LLM_MODEL={model_name}，与请求的模型名 {name} 不一致")
    return model(model_name=model_name, model_api=model_api, model_key=model_key)


def cosine(a: list[float], b: list[float]) -> float:
    """两个向量夹角的余弦相似度。"""
    if len(a) != len(b):
        raise ValueError("两个向量维度不一致")
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


def _write_json_file(path: Path, data: dict):
    """原子写入 JSON（先写临时文件再替换），避免大缓存写到一半损坏。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _cache_payload(
    embed_model: "model",
    items: list[dict],
    source: Path | None = None,
    text_chars: int | None = None,
    chunker_name: str | None = None,
) -> dict:
    """组装缓存内容：向量条目 + 源文件指纹（大小/修改时间）+ 字数 + 切块器名，供下次跳过文本提取。"""
    payload: dict = {"model": embed_model.model_name, "items": items}
    if source is not None:
        try:
            st = source.stat()
            payload["source"] = {"name": source.name, "size": st.st_size, "mtime_ns": st.st_mtime_ns}
        except OSError:
            pass
    if text_chars is not None:
        payload["chars"] = text_chars
    if chunker_name:
        payload["chunker"] = chunker_name
    return payload


def build_or_load_index(
    embed_model: "model",
    chunks: list[dict],
    cache_path: Path | None = None,
    source: Path | None = None,
    text_chars: int | None = None,
    chunker_name: str | None = None,
) -> list[dict]:
    """建向量索引并缓存；块的 id/text 未变化时直接读缓存，不再请求 embedding。

    source 传入源文件时，缓存会同时记录文件指纹（大小 + 修改时间）与切块器名，
    供 load_file_index 下次直接命中缓存、跳过 PDF/DOCX 文本提取与切块。
    大文档按批向量化，每批成功立即追加到 cache_path 对应的 .partial.jsonl 断点文件；
    中途遇到 429 限流或额度中断后，重跑会跳过已完成块继续，不会重复消耗额度。
    """
    if cache_path is None:
        if source is None:
            raise ValueError("需要提供 cache_path 或 source")
        cache_path = cache_path_for(source)
    if cache_path.exists():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            items = cached.get("items", [])
            same = (
                cached.get("model") == embed_model.model_name
                and len(items) == len(chunks)
                and all(
                    it.get("id") == c["id"] and it.get("text") == c["text"]
                    for it, c in zip(items, chunks)
                )
            )
            if same:
                # 旧缓存没有 page 字段时，用本次切块得到的页码补齐，无需重新请求 embedding
                result = [{**it, "page": c.get("page")} for it, c in zip(items, chunks)]
                if source is not None:
                    payload = _cache_payload(embed_model, result, source, text_chars, chunker_name)
                    if any(cached.get(k) != payload.get(k) for k in ("source", "chars", "chunker")):
                        _write_json_file(cache_path, payload)  # 补写文件指纹，下次可跳过文本提取
                return result
        except (json.JSONDecodeError, AttributeError, TypeError, OSError):
            pass

    partial_path = cache_path.with_suffix(".partial.jsonl")
    done: dict[str, dict] = {}
    if partial_path.exists():
        try:
            for line in partial_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                record = json.loads(line)
                if record.get("model") != embed_model.model_name:
                    continue
                for it in record.get("items", []):
                    if {"id", "text", "embedding"} <= set(it):
                        done[it["id"]] = it
        except (json.JSONDecodeError, AttributeError, TypeError, OSError):
            done = {}

    pending = [
        c for c in chunks
        if not (c["id"] in done and done[c["id"]].get("text") == c["text"])
    ]
    if len(done) and len(pending) < len(chunks):
        print(f"从断点续传：已完成 {len(chunks) - len(pending)}/{len(chunks)} 块，剩余 {len(pending)} 块", flush=True)

    if pending:
        started = time.time()
        total_batches = math.ceil(len(pending) / EMBED_MAX_BATCH_SIZE)
        for idx, start in enumerate(range(0, len(pending), EMBED_MAX_BATCH_SIZE), start=1):
            batch = pending[start:start + EMBED_MAX_BATCH_SIZE]
            vectors = _embed_batch(embed_model, [c["text"] for c in batch])
            records = [
                {"id": c["id"], "text": c["text"], "page": c.get("page"), "embedding": vec}
                for c, vec in zip(batch, vectors)
            ]
            partial_path.parent.mkdir(parents=True, exist_ok=True)
            with partial_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"model": embed_model.model_name, "items": records}, ensure_ascii=False) + "\n")
            done.update({r["id"]: r for r in records})
            print(
                f"向量化进度 {min(start + EMBED_MAX_BATCH_SIZE, len(pending))}/{len(pending)} 块"
                f"（第 {idx}/{total_batches} 批，累计 {time.time() - started:.1f}s）",
                flush=True,
            )
            if idx < total_batches:
                time.sleep(EMBED_BATCH_INTERVAL)

    items = [{**done[c["id"]], "page": c.get("page")} for c in chunks]
    _write_json_file(cache_path, _cache_payload(embed_model, items, source, text_chars, chunker_name))
    partial_path.unlink(missing_ok=True)
    return items


def _read_fresh_cache(
    embed_model: "model", source: Path, cache_path: Path, chunker_name: str
) -> dict | None:
    """缓存完整且源文件未变化（大小、修改时间与切块器都一致）时返回缓存，否则返回 None。"""
    if not cache_path.exists():
        return None
    try:
        st = source.stat()
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(cached, dict):
        return None
    fp = cached.get("source")
    if (
        cached.get("model") != embed_model.model_name
        or cached.get("chunker") != chunker_name
        or not isinstance(fp, dict)
        or fp.get("size") != st.st_size
        or fp.get("mtime_ns") != st.st_mtime_ns
    ):
        return None
    items = cached.get("items")
    if not isinstance(items, list) or not items:
        return None
    if not all(isinstance(it, dict) and {"id", "text", "embedding"} <= set(it) for it in items):
        return None
    return cached


def load_file_index(embed_model: "model", source: str | Path, chunker=None) -> tuple[list[dict], dict]:
    """快速加载文件向量索引：缓存完整且源文件未变化时直接读缓存，跳过文本提取与切块。

    chunker 默认 chunk_text（问题专区传 chunk_question_text）。
    返回 (index, info)，info 含 chars / chunks / from_cache / cache_path。
    """
    source = Path(str(source).strip().strip('"').strip("'")).expanduser()
    if not source.exists():
        raise FileNotFoundError(f"文件不存在: {source}")
    if not source.is_file():
        raise ValueError(f"不是文件: {source}")
    chunker = chunker or chunk_text
    chunker_name = getattr(chunker, "__name__", str(chunker))
    cache_file = cache_path_for(source)

    cached = _read_fresh_cache(embed_model, source, cache_file, chunker_name)
    if cached is not None:
        items = cached["items"]
        chars = cached.get("chars")
        if not isinstance(chars, int):
            chars = sum(len(it.get("text", "")) for it in items)
        return items, {"chars": chars, "chunks": len(items), "from_cache": True, "cache_path": cache_file}

    pages = extract_pages(source)
    text = pages_to_text(pages)
    chunks = chunker(text, pages)
    index = build_or_load_index(
        embed_model,
        chunks,
        cache_path=cache_file,
        source=source,
        text_chars=len(text),
        chunker_name=chunker_name,
    )
    return index, {"chars": len(text), "chunks": len(chunks), "from_cache": False, "cache_path": cache_file}


def embed_question(embed_model: "model", question: str) -> list[float]:
    """把问题向量化一次，后续可在多个索引（问题专区 / 知识库）上复用。"""
    return embed_texts(embed_model, [question])[0]


def retrieve(embed_model: "model", index: list[dict], question: str) -> list[dict]:
    """问题向量化 → 余弦相似度排序 → 阈值过滤后取 Top-K（每条含页码 page）。"""
    return score_index(index, embed_question(embed_model, question))


def score_index(
    index: list[dict],
    q_vec: list[float],
    top_k: int = TOP_K,
    threshold: float = SIMILARITY_THRESHOLD,
) -> list[dict]:
    """用问题向量对索引做余弦相似度排序，阈值过滤后取 Top-K（保留 source 等附加字段）。"""
    scored: list[dict] = []
    for it in index:
        item = {
            "id": it["id"],
            "text": it["text"],
            "page": it.get("page"),
            "score": cosine(it["embedding"], q_vec),
        }
        if it.get("source"):
            item["source"] = it["source"]
        scored.append(item)
    scored.sort(key=lambda x: x["score"], reverse=True)
    return [x for x in scored[:top_k] if x["score"] >= threshold]


def list_knowledge_files() -> list[Path]:
    """扫描 data/repository 下可读的 txt/md/pdf/docx（知识库），按 文本类 → docx → pdf 排序，供启动菜单选择。"""
    priority = {".txt": 0, ".md": 0, ".markdown": 0, ".docx": 1, ".pdf": 2}
    if not REPOSITORY_DIR.exists():
        return []
    files = [
        p for p in REPOSITORY_DIR.rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES and not p.name.startswith(".")
        and not _is_in_question_zone(p)
    ]
    return sorted(files, key=lambda p: (priority.get(p.suffix.lower(), 9), p.name.lower()))
