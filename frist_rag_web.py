"""轻量 Web 前端后端：FastAPI 提供页面 + JSON API。

启动：
    .venv/Scripts/python.exe frist_rag_web.py --port 7860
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

import rag as fr  # noqa: E402
from rag_services import RagService, save_upload_streams  # noqa: E402

HTML_PATH = BASE_DIR / "frist_rag_web.html"

_LOCK = threading.Lock()
_SERVICE = RagService()


# ---------------------------------------------------------------- 状态与索引
def _state() -> dict:
    return _SERVICE.state()


def _load_kb(label: str) -> dict:
    """加载（或复用内存缓存）知识库，返回结构化状态。"""
    state = _SERVICE.load_kb(label)
    return {"ok": True, "from_memory": state["from_memory"], "info": state["info"]}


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
        state = _SERVICE.load_kb(req.label)
        kb_info = state["info"]

        # 0) 多轮解析：补全无主语追问，或无法确定指代时直接追问用户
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
                zone_state = _SERVICE.zone_state()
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
    with _LOCK:
        saved, failed = save_upload_streams(files, fr.QUESTION_ZONE_DIR)

        note = None
        if saved:
            _SERVICE.invalidate_zone()  # 未变化文件仍命中各自缓存，不重复请求 embedding
            try:
                zone = _SERVICE.zone_state(force=True)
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
    with _LOCK:
        saved, failed = save_upload_streams(files, fr.REPOSITORY_DIR)
        for name in saved:
            # 覆盖同名文件时丢弃内存中的旧索引，下次加载/提问按新内容重建
            _SERVICE.invalidate_kb(f"repository/{name}")

        kbs = _SERVICE.kb_list()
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
