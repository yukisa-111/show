"""Web 与 Gradio 共用的 RAG 服务层。

负责知识库加载、问题专区索引缓存、文件指纹和状态统计；界面层只处理
请求/响应与展示，不再重复实现索引管理逻辑。
"""

import shutil
from pathlib import Path

import rag as fr


EMBED_MODEL_NAME = "qwen3.7-text-embedding-flash"
CHAT_MODEL_NAME = "deepseek-flash"


class RagService:
    """管理单个界面进程内的知识库与问题专区内存缓存。"""

    def __init__(self) -> None:
        self._loaded: dict[str, dict] = {}
        self._zone: dict | None = None

    @staticmethod
    def zone_signature() -> tuple:
        """返回问题专区文件指纹，用于判断联合索引是否需要重建。"""
        signature = []
        for path in fr.list_question_zone_files():
            try:
                stat = path.stat()
                signature.append(
                    (
                        path.relative_to(fr.QUESTION_ZONE_DIR).as_posix(),
                        stat.st_size,
                        stat.st_mtime_ns,
                    )
                )
            except OSError:
                continue
        return tuple(signature)

    def zone_state(self, force: bool = False) -> dict:
        """加载或复用问题专区联合索引。"""
        files = fr.list_question_zone_files()
        signature = self.zone_signature()
        if not force and self._zone is not None and self._zone.get("signature") == signature:
            return self._zone

        embed_model = fr.get_model(EMBED_MODEL_NAME) if files else None
        index = fr.build_question_zone_index(embed_model, files) if files else []
        self._zone = {
            "embed": embed_model,
            "index": index,
            "files": [path.name for path in files],
            "signature": signature,
        }
        return self._zone

    def invalidate_zone(self) -> None:
        """上传问题专区文件后调用，强制下次重新检查联合索引。"""
        self._zone = None

    @staticmethod
    def kb_list() -> list[dict]:
        """返回知识库文件列表及缓存状态。"""
        items = []
        for path in fr.list_knowledge_files():
            try:
                stat = path.stat()
                items.append(
                    {
                        "label": path.relative_to(fr.DATA_DIR).as_posix(),
                        "size_kb": round(stat.st_size / 1024, 1),
                        "cached": fr.cache_path_for(path).exists(),
                    }
                )
            except OSError:
                continue
        return items

    def zone_info(self) -> dict:
        """返回问题专区展示信息。"""
        files = []
        for path in fr.list_question_zone_files():
            try:
                stat = path.stat()
                files.append(
                    {
                        "name": path.name,
                        "size_kb": round(stat.st_size / 1024, 1),
                        "cached": fr.cache_path_for(path).exists(),
                    }
                )
            except OSError:
                continue
        zone = self._zone or {}
        return {
            "files": files,
            "loaded": bool(zone.get("index")),
            "chunks": len(zone.get("index") or []),
            "loaded_files": list(zone.get("files") or []),
            "top_k": fr.QUESTION_ZONE_TOP_K,
            "threshold": fr.QUESTION_ZONE_THRESHOLD,
        }

    def state(self) -> dict:
        """返回两个界面共用的初始化状态。"""
        kbs = self.kb_list()
        labels = [item["label"] for item in kbs]
        preferred = ("repository/习思想教材.pdf",)
        default_kb = next((label for label in preferred if label in labels), labels[0] if labels else "")
        return {
            "kbs": kbs,
            "default_kb": default_kb,
            "embed_model": EMBED_MODEL_NAME,
            "chat_model": CHAT_MODEL_NAME,
            "top_k": fr.TOP_K,
            "threshold": fr.SIMILARITY_THRESHOLD,
            "zone": self.zone_info(),
        }

    @staticmethod
    def kb_path(label: str) -> Path:
        """把界面中的知识库标签还原为本地文件路径。"""
        for path in fr.list_knowledge_files():
            if path.relative_to(fr.DATA_DIR).as_posix() == label:
                return path
        raise FileNotFoundError(f"未找到知识库: {label}")

    def load_kb(self, label: str) -> dict:
        """加载或复用知识库，返回统一的内存状态。"""
        if label in self._loaded:
            state = self._loaded[label]
            state["from_memory"] = True
            return state

        path = self.kb_path(label)
        cache_file = fr.cache_path_for(path)
        had_cache = cache_file.exists()
        embed_model = fr.get_model(EMBED_MODEL_NAME)
        index, meta = fr.load_file_index(embed_model, path)
        chat_model = fr.get_model(CHAT_MODEL_NAME)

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
            "embed_model": embed_model.model_name,
            "chat_model": chat_model.model_name,
            "model": embed_model.model_name,
            "chat": chat_model.model_name,
            "top_k": fr.TOP_K,
            "threshold": fr.SIMILARITY_THRESHOLD,
            "source_note": source_note,
        }
        state = {
            "embed": embed_model,
            "chat": chat_model,
            "index": index,
            "info": info,
            "from_memory": False,
        }
        self._loaded[label] = state
        return state

    def invalidate_kb(self, label: str) -> None:
        """覆盖同名知识库文件后丢弃旧内存索引。"""
        self._loaded.pop(label, None)


def save_upload_streams(files, target_dir: Path) -> tuple[list[str], list[str]]:
    """保存 FastAPI 上传文件流，返回 (成功文件名, 失败原因列表)。"""
    target_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []
    failed: list[str] = []
    for upload in files:
        name = Path(upload.filename or "").name
        suffix = Path(name).suffix.lower()
        if not name or suffix not in fr.SUPPORTED_SUFFIXES:
            failed.append(f"{name or '未知文件'}（不支持的类型 {suffix or '无后缀'}）")
            continue
        try:
            (target_dir / name).write_bytes(upload.file.read())
            saved.append(name)
        except OSError as exc:
            failed.append(f"{name}（{exc}）")
    return saved, failed


def save_upload_paths(uploads, target_dir: Path) -> tuple[list[str], list[str]]:
    """保存 Gradio 上传的本地文件路径，返回 (成功文件名, 失败原因列表)。"""
    target_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []
    failed: list[str] = []
    for item in uploads:
        source = item if isinstance(item, Path) else Path(getattr(item, "name", item))
        suffix = source.suffix.lower()
        if suffix not in fr.SUPPORTED_SUFFIXES:
            failed.append(f"{source.name}（不支持的类型 {suffix or '无后缀'}）")
            continue
        destination = target_dir / source.name
        try:
            if source.resolve() != destination.resolve():
                shutil.copy2(source, destination)
            saved.append(source.name)
        except OSError as exc:
            failed.append(f"{source.name}（{exc}）")
    return saved, failed
