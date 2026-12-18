"""轻量 Web 前端后端：FastAPI 提供页面 + JSON API，复用 frist_rag 的检索 / 多轮追问 / 问题专区逻辑。

启动：
    .venv/Scripts/python.exe 02_代码示例/common/frist_rag_web.py --port 7860
"""

import argparse
import sys
import threading
from pathlib import Path

import uvicorn
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import frist_rag as fr  # noqa: E402

HTML_PATH = BASE_DIR / "frist_rag_web.html"
EMBED_MODEL_NAME = "qwen3.7-text-embedding-flash"
CHAT_MODEL_NAME = "deepseek-flash"

_LOCK = threading.Lock()
# 已加载知识库的内存缓存：label -> {"embed", "chat", "index", "info"}
_LOADED: dict[str, dict] = {}
# 问题专区内存缓存：{"index", "files", "signature"}
_ZONE: dict | None = None


# ---------------------------------------------------------------- 状态与索引
def _zone_signature() -> tuple:
    """问题专区文件指纹（相对路径 + 大小 + 修改时间），用于判断是否需要重建索引。"""
    sig = []
    for p in fr.list_question_zone_files():
        try:
            st = p.stat()
            sig.append((p.relative_to(fr.QUESTION_ZONE_DIR).as_posix(), st.st_size, st.st_mtime_ns))
        except OSError:
            continue
    return tuple(sig)


def _zone_state(force: bool = False) -> dict:
    """加载（或复用内存缓存）问题专区联合索引；目录内容变化时自动重建。"""
    global _ZONE
    files = fr.list_question_zone_files()
    sig = _zone_signature()
    if not force and _ZONE is not None and _ZONE.get("signature") == sig:
        return _ZONE
    index = fr.build_question_zone_index(fr.get_model(EMBED_MODEL_NAME), files) if files else []
    _ZONE = {"index": index, "files": [p.name for p in files], "signature": sig}
    return _ZONE


def _kb_list() -> list[dict]:
    out = []
    for p in fr.list_knowledge_files():
        try:
            st = p.stat()
            out.append(
                {
                    "label": p.relative_to(fr.DATA_DIR).as_posix(),
                    "size_kb": round(st.st_size / 1024, 1),
                    "cached": fr.cache_path_for(p).exists(),
                }
            )
        except OSError:
            continue
    return out


def _zone_info() -> dict:
    files = fr.list_question_zone_files()
    files_out = []
    for p in files:
        try:
            st = p.stat()
            files_out.append(
                {
                    "name": p.name,
                    "size_kb": round(st.st_size / 1024, 1),
                    "cached": fr.cache_path_for(p).exists(),
                }
            )
        except OSError:
            continue
    return {
        "files": files_out,
        "loaded": bool(_ZONE and _ZONE.get("index")),
        "chunks": len(_ZONE["index"]) if _ZONE and _ZONE.get("index") else 0,
        "loaded_files": list(_ZONE["files"]) if _ZONE else [],
        "top_k": fr.QUESTION_ZONE_TOP_K,
        "threshold": fr.QUESTION_ZONE_THRESHOLD,
    }


def _state() -> dict:
    kbs = _kb_list()
    labels = [k["label"] for k in kbs]
    preferred = ("repository/习思想教材.pdf",)
    default_kb = next((x for x in preferred if x in labels), labels[0] if labels else "")
    return {
        "kbs": kbs,
        "default_kb": default_kb,
        "embed_model": EMBED_MODEL_NAME,
        "chat_model": CHAT_MODEL_NAME,
        "top_k": fr.TOP_K,
        "threshold": fr.SIMILARITY_THRESHOLD,
        "zone": _zone_info(),
    }


def _load_kb(label: str) -> dict:
    """加载（或复用内存缓存）知识库，返回结构化状态。"""
    if label in _LOADED:
        return {"ok": True, "from_memory": True, "info": _LOADED[label]["info"]}

    path = None
    for p in fr.list_knowledge_files():
        if p.relative_to(fr.DATA_DIR).as_posix() == label:
            path = p
            break
    if path is None:
        raise FileNotFoundError(f"未找到知识库: {label}")

    cache_file = fr.cache_path_for(path)
    had_cache = cache_file.exists()
    embed = fr.get_model(EMBED_MODEL_NAME)
    index, meta = fr.load_file_index(embed, path)
    chat = fr.get_model(CHAT_MODEL_NAME)

    if meta["from_cache"]:
        source_note = "命中缓存，已跳过文本提取"
    elif had_cache:
        source_note = "校验旧缓存后直接复用向量"
    else:
        source_note = "本次新建向量"

    info = {
        "label": label,
        "chars": meta["chars"],
        "chunks": meta["chunks"],
        "vectors": len(index),
        "dims": len(index[0]["embedding"]) if index else 0,
        "embed_model": embed.model_name,
        "chat_model": chat.model_name,
        "top_k": fr.TOP_K,
        "threshold": fr.SIMILARITY_THRESHOLD,
        "source_note": source_note,
    }
    _LOADED[label] = {"embed": embed, "chat": chat, "index": index, "info": info}
    return {"ok": True, "from_memory": False, "info": info}


def _hit_out(hit: dict, zone: bool = False) -> dict:
    out = {
        "id": hit["id"],
        "page": hit.get("page"),
        "score": round(float(hit["score"]), 3),
        "text": hit["text"],
    }
    if zone:
        out["source"] = hit.get("source")
    return out


def _ask(req: "AskReq") -> dict:
    """一次提问：多轮解析 → 问题专区优先检索 → 知识库补充 → 带引用生成。"""
    question = (req.question or "").strip()
    if not question:
        return {"ok": False, "error": "请输入问题。"}

    history = [
        {"role": m.get("role"), "content": str(m.get("content", ""))}
        for m in (req.history or [])
        if isinstance(m, dict) and m.get("role") in ("user", "assistant")
    ]

    try:
        _load_kb(req.label)
        state = _LOADED[req.label]
        kb_info = state["info"]

        # 0) 多轮上下文解析：补全无主语追问，或无法确定指代时直接追问用户
        resolved = fr.resolve_question(state["chat"], question, history)
        if resolved["type"] == "clarify":
            clarify = resolved["question"]
            return {
                "ok": True,
                "answer": clarify,
                "clarify": True,
                "resolved": {"type": "clarify", "question": clarify},
                "zone_enabled": req.zone_enabled,
                "zone_hits": [],
                "main_hits": [],
                "zone_message": None,
                "kb": req.label,
                "kb_info": kb_info,
            }

        search_question = resolved["question"]

        # 1) 问题专区：默认启用，先检索；失败或为空时给出提示，不影响知识库回答
        zone_hits: list[dict] = []
        zone_message: str | None = None
        zone_state: dict | None = None
        if req.zone_enabled:
            try:
                zone_state = _zone_state()
                if not zone_state["index"]:
                    zone_message = "问题专区暂无可用文件（可在左侧上传试卷 / 题库）。"
            except Exception as exc:
                zone_message = f"问题专区加载失败：{type(exc).__name__}: {exc}，本次仅用知识库回答。"

        # 2) 用补全后的独立问题向量化一次，依次在问题专区、知识库检索
        q_vec = fr.embed_question(state["embed"], search_question)
        if zone_state and zone_state["index"]:
            zone_hits = fr.score_index(
                zone_state["index"], q_vec, fr.QUESTION_ZONE_TOP_K, fr.QUESTION_ZONE_THRESHOLD
            )
        main_hits = fr.score_index(state["index"], q_vec)
        zone_texts = {h["text"].strip() for h in zone_hits}
        main_hits = [h for h in main_hits if h["text"].strip() not in zone_texts]

        # 3) 合并证据生成回答：问题专区优先，知识库补充
        answer = fr.generate_answer(state["chat"], search_question, main_hits, zone_hits=zone_hits)
        return {
            "ok": True,
            "answer": answer,
            "clarify": False,
            "resolved": resolved,
            "zone_enabled": req.zone_enabled,
            "zone_hits": [_hit_out(h, zone=True) for h in zone_hits],
            "main_hits": [_hit_out(h) for h in main_hits],
            "zone_message": zone_message,
            "kb": req.label,
            "kb_info": kb_info,
        }
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


# ---------------------------------------------------------------- API
class LoadReq(BaseModel):
    label: str


class AskReq(BaseModel):
    label: str
    question: str
    history: list[dict] = Field(default_factory=list)
    zone_enabled: bool = True


app = FastAPI(title="最小 RAG Web")


@app.get("/")
def index():
    return FileResponse(HTML_PATH, media_type="text/html; charset=utf-8")


@app.get("/favicon.ico")
def favicon():
    return Response(status_code=204)


@app.get("/api/state")
def api_state():
    with _LOCK:
        return _state()


@app.post("/api/load")
def api_load(req: LoadReq):
    with _LOCK:
        try:
            return _load_kb(req.label)
        except Exception as exc:
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


@app.post("/api/ask")
def api_ask(req: AskReq):
    with _LOCK:
        return _ask(req)


@app.post("/api/upload")
def api_upload(files: list[UploadFile] = File(...)):
    """把上传的试卷 / 题库文件保存进问题专区目录（data/question/）并重建索引。"""
    global _ZONE

    fr.QUESTION_ZONE_DIR.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []
    failed: list[str] = []

    with _LOCK:
        for uf in files:
            name = Path(uf.filename or "").name
            suffix = Path(name).suffix.lower()
            if not name or suffix not in fr.SUPPORTED_SUFFIXES:
                failed.append(f"{name or '未知文件'}（不支持的类型 {suffix or '无后缀'}）")
                continue
            dst = fr.QUESTION_ZONE_DIR / name
            try:
                dst.write_bytes(uf.file.read())
                saved.append(name)
            except OSError as exc:
                failed.append(f"{name}（{exc}）")

        note = None
        if saved:
            _ZONE = None  # 强制重建联合索引（未变化文件仍命中各自缓存，不重复请求 embedding）
            try:
                zone = _zone_state(force=True)
                note = (
                    f"已加入 {len(saved)} 个文件：{'、'.join(saved)}；"
                    f"问题专区共 {len(zone['files'])} 个文件、{len(zone['index'])} 块。"
                )
            except Exception as exc:
                note = f"已保存 {'、'.join(saved)}，但建立索引失败：{type(exc).__name__}: {exc}"
        failed_note = ("未加入：" + "；".join(failed)) if failed else None
        return {
            "ok": bool(saved),
            "saved": saved,
            "failed": failed,
            "note": note,
            "failed_note": failed_note,
            "state": _state(),
        }


@app.post("/api/upload_kb")
def api_upload_kb(files: list[UploadFile] = File(...)):
    """把上传的知识库文件保存进知识库目录（data/repository/），刷新列表；首次加载时再向量化。"""
    fr.REPOSITORY_DIR.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []
    failed: list[str] = []

    with _LOCK:
        for uf in files:
            name = Path(uf.filename or "").name
            suffix = Path(name).suffix.lower()
            if not name or suffix not in fr.SUPPORTED_SUFFIXES:
                failed.append(f"{name or '未知文件'}（不支持的类型 {suffix or '无后缀'}）")
                continue
            dst = fr.REPOSITORY_DIR / name
            try:
                dst.write_bytes(uf.file.read())
                saved.append(name)
                # 覆盖同名文件时丢弃内存中的旧索引，下次加载/提问按新内容重建
                _LOADED.pop(f"repository/{name}", None)
            except OSError as exc:
                failed.append(f"{name}（{exc}）")

        kbs = _kb_list()
        note = None
        if saved:
            note = (
                f"已加入 {len(saved)} 个文件：{'、'.join(saved)}；"
                f"知识库共 {len(kbs)} 个文件，选择后点击「加载知识库」或直接提问即可建立索引。"
            )
        failed_note = ("未加入：" + "；".join(failed)) if failed else None
        return {
            "ok": bool(saved),
            "saved": saved,
            "failed": failed,
            "note": note,
            "failed_note": failed_note,
            "state": _state(),
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="最小 RAG 轻量 Web 前端后端")
    parser.add_argument("--port", type=int, default=7860, help="监听端口，默认 7860")
    parser.add_argument("--host", default="127.0.0.1", help="监听地址，默认 127.0.0.1")
    args = parser.parse_args()
    print(f"服务已启动: http://{args.host}:{args.port}/", flush=True)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
