"""文件文本提取与切块：TXT / Markdown / DOCX / PDF。"""

import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

from .config import (
    CHUNK_MAX_CHARS,
    CHUNK_OVERLAP,
    DOCX_SUFFIXES,
    LONG_TEXT_THRESHOLD,
    PDF_SUFFIXES,
    SENTENCES_PER_CHUNK,
    SUPPORTED_SUFFIXES,
    TEXT_SUFFIXES,
    WORD_NS,
)

def read_plain_text(path: Path) -> str:
    """读取纯文本文件：优先 UTF-8（含 BOM），失败时回退 GB18030。"""
    raw = path.read_bytes()
    for encoding in ("utf-8-sig", "gb18030"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise ValueError(f"无法识别文件编码（已尝试 UTF-8 / GB18030）: {path}")


def read_docx_text(path: Path) -> str:
    """仅提取 .docx 正文文本（段落文本、表格文本），忽略图片、样式和页眉页脚。"""
    try:
        with zipfile.ZipFile(path) as zf:
            document_xml = zf.read("word/document.xml")
    except zipfile.BadZipFile as exc:
        raise ValueError(f"不是有效的 .docx 文件: {path}") from exc
    except KeyError as exc:
        raise ValueError(f".docx 中缺少 word/document.xml: {path}") from exc

    root = ET.fromstring(document_xml)
    paragraphs: list[str] = []
    for para in root.iter(f"{WORD_NS}p"):
        pieces: list[str] = []
        for node in para.iter():
            if node.tag == f"{WORD_NS}t" and node.text:
                pieces.append(node.text)
            elif node.tag == f"{WORD_NS}tab":
                pieces.append("\t")
            elif node.tag in (f"{WORD_NS}br", f"{WORD_NS}cr"):
                pieces.append("\n")
        line = "".join(pieces).strip()
        if line:
            paragraphs.append(line)
    return "\n".join(paragraphs)


def read_pdf_pages(path: Path) -> list[tuple[int, str]]:
    """提取 .pdf 每页文字层，返回 [(页码(1 起), 该页文本)]；扫描版（无文字层）会报错提示。"""
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise RuntimeError("读取 PDF 需要 pypdf，请先执行: pip install pypdf") from exc

    try:
        reader = PdfReader(str(path))
    except Exception as exc:
        raise ValueError(f"无法打开 PDF 文件: {path}（{exc}）") from exc

    if reader.is_encrypted:
        try:
            reader.decrypt("")  # 尝试空密码解密
        except Exception as exc:
            raise ValueError(f"PDF 已加密且需要密码，无法读取文本: {path}") from exc

    pages: list[tuple[int, str]] = []
    for page_no, page in enumerate(reader.pages, start=1):
        page_text = (page.extract_text() or "").strip()
        if page_text:
            pages.append((page_no, page_text))
    if not pages:
        raise ValueError(f"PDF 中没有提取到文字层（可能是扫描版图片 PDF，需先 OCR）: {path}")
    return pages


def pages_to_text(pages: list[tuple[int | None, str]]) -> str:
    """把 [(页码, 文本)] 拼回全文：纯文本/Word 直接返回，PDF 用换行连接各页。"""
    if len(pages) == 1 and pages[0][0] is None:
        return pages[0][1]
    return "\n".join(text for _, text in pages if text)


def extract_pages(path: str | Path) -> list[tuple[int | None, str]]:
    """统一入口：读取 .txt/.md/.pdf/.docx，返回 [(页码, 文本)]。

    PDF 为真实页码（从 1 起）；txt/md/docx 没有固定分页，页码为 None。
    """
    file_path = Path(str(path).strip().strip('"').strip("'")).expanduser()
    if not file_path.exists():
        raise FileNotFoundError(f"文件不存在: {file_path}")
    if not file_path.is_file():
        raise ValueError(f"不是文件: {file_path}")

    suffix = file_path.suffix.lower()
    if suffix in TEXT_SUFFIXES:
        raw_pages = [(None, read_plain_text(file_path))]
    elif suffix in DOCX_SUFFIXES:
        raw_pages = [(None, read_docx_text(file_path))]
    elif suffix in PDF_SUFFIXES:
        raw_pages = read_pdf_pages(file_path)
    elif suffix == ".doc":
        raise ValueError("不支持旧版 .doc 格式，请另存为 .docx 后再读取")
    else:
        raise ValueError(f"不支持的文件类型 {suffix!r}，仅支持: {', '.join(sorted(SUPPORTED_SUFFIXES))}")

    pages: list[tuple[int | None, str]] = []
    for page_no, page_text in raw_pages:
        normalized = re.sub(r"\r\n?", "\n", page_text).replace("\xa0", " ").strip()
        if normalized or page_no is None:
            pages.append((page_no, normalized))
    if not any(text.strip() for _, text in pages):
        raise ValueError(f"未提取到任何文本: {file_path}")
    return pages


def extract_text(path: str | Path) -> str:
    """统一入口：按扩展名读取 .txt/.md/.pdf/.docx 并只返回纯文本。"""
    pages = extract_pages(path)
    text = pages_to_text(pages)
    if not text.strip():
        raise ValueError(f"未提取到任何文本: {path}")
    return text


def _normalize_page_flow(page_text: str) -> str:
    """与长文档切块一致的空白折叠，用于把整篇 flow 与各页文本对齐。"""
    return re.sub(r"\s+", " ", (page_text or "").replace("\xa0", " ")).strip()


def _flow_page_spans(pages: list[tuple[int | None, str]]) -> list[tuple[int, int, int | None]]:
    """计算每页文本在整篇 flow 中的字符区间，返回 [(start, end, page_no)]。"""
    spans: list[tuple[int, int, int | None]] = []
    cursor = 0
    for page_no, page_text in pages:
        page_flow = _normalize_page_flow(page_text)
        if not page_flow:
            continue
        if cursor > 0:
            cursor += 1  # 页与页之间折叠空白后剩下的一个空格
        spans.append((cursor, cursor + len(page_flow), page_no))
        cursor += len(page_flow)
    return spans


def _dominant_page(spans: list[tuple[int, int, int | None]], start: int, end: int) -> int | None:
    """区间 [start, end) 覆盖字符最多的那一页即该块的主页码。"""
    best_page: int | None = None
    best_overlap = 0
    for s, e, page_no in spans:
        overlap = min(e, end) - max(s, start)
        if overlap > best_overlap:
            best_overlap = overlap
            best_page = page_no
    return best_page


def split_long_text(
    text: str,
    max_chars: int = CHUNK_MAX_CHARS,
    overlap: int = CHUNK_OVERLAP,
    pages: list[tuple[int | None, str]] | None = None,
) -> list[dict]:
    """长文档切块：先合并 PDF 硬换行，再按句聚合到约 max_chars 字，相邻块保留约 overlap 字重叠。

    传入 pages=[(页码, 该页文本), ...] 时，每块附带 "page" 字段（覆盖字符最多的那一页）；
    传 None（纯文本/Word）时 page 为 None。
    """
    if max_chars <= 0:
        raise ValueError("max_chars 必须大于 0")
    if overlap < 0 or overlap >= max_chars:
        raise ValueError("overlap 必须满足 0 <= overlap < max_chars")

    flow = re.sub(r"\s+", " ", text.replace("\xa0", " ")).strip()
    spans = _flow_page_spans(pages) if pages else []
    if spans and spans[-1][1] != len(flow):
        spans = []  # 页码区间与全文对不上时放弃页码，避免标错页

    sentences: list[tuple[str, int, int]] = []
    cursor = 0
    for part in re.split(r"(?<=[。！？!?；;])", flow):
        if part:
            stripped = part.strip()
            if stripped:
                lead = len(part) - len(part.lstrip())
                start = cursor + lead
                sentences.append((stripped, start, start + len(stripped)))
            cursor += len(part)

    pieces: list[tuple[str, int, int]] = []
    for sentence, s_start, s_end in sentences:
        if len(sentence) <= max_chars:
            pieces.append((sentence, s_start, s_end))
        else:  # 超长且无标点的片段硬切，避免单块失控
            for i in range(0, len(sentence), max_chars):
                sub = sentence[i:i + max_chars]
                pieces.append((sub, s_start + i, s_start + i + len(sub)))

    chunks: list[tuple[str, int | None]] = []
    current: list[tuple[str, int, int]] = []
    current_len = 0

    def emit():
        if current:
            chunk_str = "".join(p[0] for p in current)
            page = _dominant_page(spans, current[0][1], current[-1][2]) if spans else None
            chunks.append((chunk_str, page))

    for piece, p_start, p_end in pieces:
        if current and current_len + len(piece) > max_chars:
            emit()
            tail: list[tuple[str, int, int]] = []
            tail_len = 0
            for prev in reversed(current):
                if tail_len + len(prev[0]) > overlap:
                    break
                tail.insert(0, prev)
                tail_len += len(prev[0])
            current, current_len = tail, tail_len
        current.append((piece, p_start, p_end))
        current_len += len(piece)
    emit()
    return [
        {"id": f"S{idx}", "text": chunk_str, "page": page}
        for idx, (chunk_str, page) in enumerate(c for c in chunks if c[0].strip())
    ]


def split_qa_chunks(text: str) -> list[dict] | None:
    """识别【问题】…【答案】… 结构的问答库：每个问答对作为一个独立块，整题整答一起召回。"""
    starts = [m.start() for m in re.finditer(r"(?m)^\s*【问题】", text)]
    if not starts:
        return None
    blocks: list[str] = []
    for i, start in enumerate(starts):
        end = starts[i + 1] if i + 1 < len(starts) else len(text)
        block = text[start:end].strip()
        if block:
            blocks.append(block)
    if not blocks:
        return None
    return [{"id": f"S{idx}", "text": block, "page": None} for idx, block in enumerate(blocks)]


_EXAM_SECTION_RE = re.compile(r"^\s*[（(]?[一二三四五六七八九十]{1,3}[）)]?\s*[、.．]")


_EXAM_QUESTION_RE = re.compile(r"^\s*(\d{1,3})\s*[、.．)）]\s*(?!\d)")


def split_exam_chunks(text: str) -> list[dict] | None:
    """识别试卷结构：按题号（1. 2. 3. …）把每道题连同其后的【答案】/解析切成独立块。

    - 每个大题标题（如“一、填空题”）出现时题号重新从 1 开始，并把大题名附到题目文本开头；
    - 只接受按顺序递增的题号，答案里自带的编号分点不会被误判成新题；
    - 识别不到至少 2 道题时返回 None（回退到普通切块）。
    """
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    expected = 1
    section = ""
    blocks: list[tuple[str, list[str]]] = []
    current: list[str] = []
    in_question = False

    def flush():
        nonlocal current, in_question
        if in_question and current:
            body = [ln.rstrip() for ln in current]
            while body and not body[-1].strip():
                body.pop()
            if body:
                blocks.append((section, body))
        current = []
        in_question = False

    for line in lines:
        if _EXAM_SECTION_RE.match(line):
            flush()
            section = re.sub(r"[（(].*$", "", line.strip()).strip()
            expected = 1
            continue
        match = _EXAM_QUESTION_RE.match(line)
        if match and int(match.group(1)) == expected:
            flush()
            current = [line.rstrip()]
            in_question = True
            expected += 1
            continue
        if in_question:
            current.append(line.rstrip())
    flush()

    if len(blocks) < 2:
        return None
    chunks: list[dict] = []
    for idx, (sec, body) in enumerate(blocks):
        chunk_text = "\n".join(([sec] if sec else []) + body).strip()
        if chunk_text:
            chunks.append({"id": f"S{idx}", "text": chunk_text, "page": None})
    return chunks if len(chunks) >= 2 else None


def chunk_pages(pages: list[tuple[int | None, str]]) -> list[dict]:
    """按 [(页码, 文本)] 切块：长文档整篇切并标主导页；短文档按页分别切，每块带所在页。"""
    text = pages_to_text(pages)
    if len(text) > LONG_TEXT_THRESHOLD:
        return split_long_text(text, pages=pages)
    if len(pages) == 1 and pages[0][0] is None:
        qa_chunks = split_qa_chunks(text)
        if qa_chunks is not None:
            return qa_chunks
        return [
            {"id": c["id"], "text": c["text"], "page": None}
            for c in mathscore(text).split_text(SENTENCES_PER_CHUNK)
        ]
    chunks: list[dict] = []
    for page_no, page_text in pages:
        if not page_text.strip():
            continue
        for c in mathscore(page_text).split_text(SENTENCES_PER_CHUNK):
            chunks.append({"text": c["text"], "page": page_no})
    return [{"id": f"S{i}", "text": c["text"], "page": c["page"]} for i, c in enumerate(chunks)]


def chunk_text(text: str, pages: list[tuple[int | None, str]] | None = None) -> list[dict]:
    """短文本沿用每 3 句一块；超过 LONG_TEXT_THRESHOLD 字的长文档改用约 400 字一块 + 重叠。

    pages 存在时传入 extract_pages 的结果，每块会附带 "page" 页码；否则 page 为 None。
    """
    if pages is not None:
        return chunk_pages(pages)
    return chunk_pages([(None, text)])


class mathscore:
    def __init__(self, text: str):
        self.text = text

    def split_text(self, sentences_per_chunk: int = SENTENCES_PER_CHUNK):
        """按换行和中英文标点切句（保留标点），每 sentences_per_chunk 句合成一个 chunk。"""
        if sentences_per_chunk <= 0:
            raise ValueError("sentences_per_chunk 必须大于 0")

        text = re.sub(r"\r\n?", "\n", self.text or "")
        parts = re.split(r"(?<=[。！？!?，,])|\n+", text)
        sentences = [p.strip() for p in parts if p and p.strip()]

        for idx, start in enumerate(range(0, len(sentences), sentences_per_chunk)):
            yield {
                "id": f"S{idx}",
                "text": "".join(sentences[start:start + sentences_per_chunk]),
            }

    def __str__(self):
        return f"text: {self.text}, length: {len(self.text)}"
