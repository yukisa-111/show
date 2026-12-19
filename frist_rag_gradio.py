"""最小 RAG 的 Gradio 可视化界面：问题专区（默认启用，优先检索）+ 知识库选择 → 提问 → 对话 + 检索详情。"""

import argparse
import sys
from pathlib import Path

import gradio as gr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rag as fr  # noqa: E402
from rag_services import RagService, save_upload_paths  # noqa: E402

_SERVICE = RagService()

STATUS_TEMPLATE = (
    "**当前知识库**：`{label}`  \n"
    "- 提取文本：{chars} 字，切分 {chunks} 块  \n"
    "- 向量索引：{vectors} 条（{source}，{dims} 维，模型 `{model}`）  \n"
    "- 对话模型：`{chat}` ｜ 检索参数：Top-{top_k}、阈值 {threshold}"
)

USAGE_TEMPLATE = (
    "请选择知识库并点击「加载 / 切换知识库」，或直接在下方提问（首次提问会自动加载）。\n\n"
    "**问题专区默认启用**：先在「问题专区」检索试卷 / 题库，再用下方所选知识库补充。\n\n"
    "未缓存的大文件首次加载会分批向量化，遇到 429 会自动退避重试并保存断点，中途失败可再次点击加载续传。\n\n"
    "知识库目录（`{data_dir}`）下可用知识库：{items}"
)


def kb_labels() -> list[str]:
    return [item["label"] for item in _SERVICE.kb_list()]


def load_kb(label: str) -> str:
    """加载（或复用内存缓存）知识库，返回状态 Markdown。"""
    if not label:
        return "请先选择一个知识库。"
    try:
        state = _SERVICE.load_kb(label)
        source = "内存缓存" if state["from_memory"] else state["info"]["source_note"]
        return STATUS_TEMPLATE.format(**state["info"], source=source)
    except Exception as exc:  # 界面里把错误显示出来，而不是让回调静默失败
        return f"❌ 加载失败：`{type(exc).__name__}: {exc}`"


def zone_status_md() -> str:
    """问题专区状态：文件清单 + 内存索引状态（用于界面展示）。"""
    files = fr.list_question_zone_files()
    lines = [f"**问题专区**（`{fr.QUESTION_ZONE_DIR}`，默认启用，每次提问优先检索）", ""]
    if not files:
        lines.append("暂无文件。可在下方上传试卷 / 题库文件（txt、md、docx、pdf），或把文件复制到该目录。")
    else:
        for p in files:
            cached = "已缓存向量" if fr.cache_path_for(p).exists() else "未向量化（首次使用自动向量化）"
            size = p.stat().st_size / 1024
            lines.append(f"- `{p.relative_to(fr.DATA_DIR).as_posix()}`（{size:.1f} KB · {cached}）")
    lines.append("")
    zone = _SERVICE.zone_info()
    if zone["loaded"]:
        lines.append(
            f"索引状态：已加载 {zone['chunks']} 块（来自 {len(zone['loaded_files'])} 个文件：{'、'.join(zone['loaded_files'])}）；"
            f"检索参数 Top-{fr.QUESTION_ZONE_TOP_K}、阈值 {fr.QUESTION_ZONE_THRESHOLD}"
        )
    else:
        lines.append("索引状态：尚未加载（勾选启用后，首次提问或添加文件时自动建立索引）")
    return "\n".join(lines)


def ensure_zone_loaded() -> dict:
    """加载（或复用内存缓存）问题专区联合索引；目录内容变化时自动重建。"""
    return _SERVICE.zone_state()


def add_zone_files(uploads) -> tuple[str, None]:
    """把上传的试卷 / 题库文件保存进问题专区目录并重建索引；返回 (状态 Markdown, 清空上传框)。"""
    if not uploads:
        return zone_status_md() + "\n\n_请先选择要上传的文件。_", None
    if isinstance(uploads, (str, Path)):
        uploads = [uploads]

    saved, failed = save_upload_paths(uploads, fr.QUESTION_ZONE_DIR)

    notes: list[str] = []
    if saved:
        _SERVICE.invalidate_zone()  # 未变化的文件仍命中各自的向量缓存，不会重复请求 embedding
        try:
            state = ensure_zone_loaded()
            notes.append(
                f"已加入 {len(saved)} 个文件：{'、'.join(saved)}；当前问题专区共 {len(state['files'])} 个文件、{len(state['index'])} 块。"
            )
        except Exception as exc:
            notes.append(f"已保存 {'、'.join(saved)}，但建立索引失败：`{type(exc).__name__}: {exc}`")
    if failed:
        notes.append("未加入：" + "；".join(failed))
    return zone_status_md() + "\n\n" + "\n\n".join(notes), None


def _hit_markdown(rank: int, hit: dict, zone: bool = False) -> list[str]:
    page = hit.get("page")
    page_label = f"第 {page} 页" if page is not None else "—"
    raw = hit["text"].replace("\r\n", "\n").strip()
    quote = "\n".join(f"> {line}" if line else ">" for line in raw.splitlines()) or ">"
    if zone:
        head = (
            f"### {rank}. [{hit['id']}] ｜ 问题专区 / {hit.get('source') or '—'}"
            f" ｜ 页码：{page_label} ｜ 相似度：{hit['score']:.3f}"
        )
    else:
        head = f"### {rank}. [{hit['id']}] ｜ 页码：{page_label} ｜ 相似度：{hit['score']:.3f}"
    return [head, "", "**库中原文**：", "", quote, ""]


def format_detail(
    question: str,
    zone_hits: list[dict],
    main_hits: list[dict],
    zone_enabled: bool = True,
    zone_message: str | None = None,
    resolved_note: str | None = None,
    tool_note: str | None = None,
) -> str:
    """检索详情：问题专区命中（优先） + 知识库命中，均显示原文与相似度。"""
    lines = [f"**问题**：{question}", ""]
    if resolved_note:
        lines.extend([resolved_note, ""])
    if tool_note:
        lines.extend(["## Agent 工具调用", "", tool_note, ""])
    lines.extend(["## 一、问题专区（优先检索）", ""])
    if not zone_enabled:
        lines.append("_问题专区已关闭，本次未参与检索。_")
    elif zone_message:
        lines.append(zone_message)
    elif not zone_hits:
        lines.append(f"_未检索到相似度 ≥ {fr.QUESTION_ZONE_THRESHOLD} 的题目片段。_")
    else:
        for rank, hit in enumerate(zone_hits, start=1):
            lines.extend(_hit_markdown(rank, hit, zone=True))

    lines.extend(["", "## 二、知识库", ""])
    if not main_hits:
        lines.append(f"_未检索到相似度 ≥ {fr.SIMILARITY_THRESHOLD} 的片段。_")
    else:
        for rank, hit in enumerate(main_hits, start=1):
            lines.extend(_hit_markdown(rank, hit))
    return "\n".join(lines)


def ask(zone_enabled: bool, label: str, question: str, history: list[dict] | None):
    """回答一个问题：先检索问题专区（默认启用），再检索所选知识库，合并证据生成回答。

    返回 (更新后的对话记录, 清空的输入框, 检索详情 Markdown, 问题专区状态)。
    """
    question = (question or "").strip()
    history = list(history or [])
    if not question:
        return history, "", "_请输入问题后再发送。_", zone_status_md()

    try:
        if not label:
            return history, question, load_kb(label), zone_status_md()
        try:
            state = _SERVICE.load_kb(label)
        except Exception as exc:
            return history, question, f"❌ 加载失败：`{type(exc).__name__}: {exc}`", zone_status_md()

        # 1) 先准备问题专区索引（默认启用）；具体检索由 Agent 通过工具申请
        zone_message: str | None = None
        zone_state: dict | None = None
        if zone_enabled:
            try:
                zone_state = ensure_zone_loaded()
                if not zone_state["index"]:
                    zone_message = "_问题专区暂无可用文件（可在上方上传试卷）。_"
            except Exception as exc:
                zone_message = f"⚠️ 问题专区加载失败：`{type(exc).__name__}: {exc}`，本次仅用知识库回答。"

        # 2) Agent：问题 → 申请调用工具 → 白名单校验/执行 → 工具结果回传 → 输出
        agent_result = fr.run_agent(
            state["chat"],
            question,
            history,
            state["index"],
            state["embed"],
            zone_index=zone_state["index"] if zone_state else None,
            zone_enabled=zone_enabled,
        )
        resolved = agent_result["resolved"]
        if agent_result["clarify"]:
            clarify = agent_result["answer"]
            history.append({"role": "user", "content": question})
            history.append({"role": "assistant", "content": clarify})
            detail = (
                f"**问题**：{question}\n\n"
                "**上下文解析**：问题缺少主语，且无法从对话中确定指代对象，需要先追问确认。\n\n"
                f"> {clarify}"
            )
            return history, "", detail, zone_status_md()

        search_question = resolved["question"]
        resolved_note = (
            f"_已结合上文理解为：**{search_question}**_" if resolved["type"] == "rewrite" else None
        )
        zone_hits = agent_result["zone_hits"]
        main_hits = agent_result["main_hits"]
        answer = agent_result["answer"]
        tool_note = None
        if agent_result["tool_trace"]:
            tool_note = "\n".join(
                f"- `{step['name']}` → {step['count']} 条" if step["ok"] else f"- `{step['name']}` → 失败：{step['error']}"
                for step in agent_result["tool_trace"]
            )
        detail = format_detail(
            question,
            zone_hits,
            main_hits,
            zone_enabled=zone_enabled,
            zone_message=zone_message,
            resolved_note=resolved_note,
            tool_note=tool_note,
        )
    except Exception as exc:
        answer = f"调用失败：{type(exc).__name__}: {exc}"
        detail = f"**问题**：{question}\n\n❌ {answer}"

    history.append({"role": "user", "content": question})
    history.append({"role": "assistant", "content": answer})
    return history, "", detail, zone_status_md()


def build_ui() -> gr.Blocks:
    labels = kb_labels()
    preferred = ("repository/习思想教材.pdf",)
    default_label = next((x for x in preferred if x in labels), labels[0] if labels else None)
    kb_hint = (
        "、".join(f"`{x}`" for x in labels)
        if labels
        else f"（{fr.DATA_DIR} 下没有可用文件）"
    )

    with gr.Blocks(title="最小 RAG 可视化（问题专区优先）") as demo:
        gr.Markdown(
            "# 最小 RAG 可视化\n"
            f"读取知识库目录 `{fr.DATA_DIR}` 下的 txt / md / pdf / docx → 切块 → 向量化 → 检索 Top-K → 带 `[S#]` / `[Q#]` 引用回答；"
            "低于阈值直接拒答。\n\n"
            "**问题专区默认启用**：每次提问先检索问题专区（试卷 / 题库，命中记为 `[Q#]`），"
            "再检索下方所选知识库作为补充（命中记为 `[S#]`），回答时优先依据问题专区内容。\n\n"
            "**支持多轮追问**：没有主语的问题（如“具体内容”“它呢”）会结合上文补全后再检索回答；"
            "上文没有对应对象或指代不明确时会先向你追问确认。"
        )

        with gr.Row():
            kb = gr.Dropdown(
                choices=labels,
                value=default_label,
                label="其他知识库（补充来源）",
                info=f"知识库目录 {fr.DATA_DIR} 下支持的文件（问题专区文件不在此列，始终单独优先检索）",
                scale=4,
            )
            load_btn = gr.Button("加载 / 切换知识库", scale=1)

        zone_enabled = gr.Checkbox(
            value=True,
            label="启用问题专区（默认启用）",
            info="勾选后每次提问先检索问题专区，再检索所选知识库补充；取消勾选则只用所选知识库回答",
        )

        status = gr.Markdown(
            f"尚未加载知识库。\n\n{USAGE_TEMPLATE.format(data_dir=fr.DATA_DIR, items=kb_hint)}"
        )

        with gr.Accordion("问题专区（试卷 / 题库，优先检索，默认启用）", open=True):
            zone_status = gr.Markdown(zone_status_md())
            with gr.Row():
                zone_upload = gr.File(
                    label="输入试卷 / 题库文件（txt / md / docx / pdf，可多选）",
                    file_count="multiple",
                    file_types=[".txt", ".md", ".docx", ".pdf"],
                    type="filepath",
                    scale=4,
                )
                zone_add_btn = gr.Button("加入问题专区并索引", scale=1)

        chatbot = gr.Chatbot(label="问答记录", height=380, placeholder="在下面输入问题开始提问~")

        with gr.Row():
            question = gr.Textbox(
                label="问题",
                placeholder="例如：简述“四个自信”的具体内容。（回车或点发送提交）",
                lines=1,
                max_lines=4,
                scale=5,
            )
            ask_btn = gr.Button("发送", variant="primary", scale=1)

        clear_btn = gr.Button("清空对话", size="sm")

        with gr.Accordion("检索详情（问题专区优先 + 知识库 Top-K 命中原文）", open=True):
            detail = gr.Markdown("_尚未提问。_")

        # 不在下拉变化时自动加载：避免误选未缓存的大文件就立即触发整本向量化消耗额度
        load_btn.click(fn=load_kb, inputs=kb, outputs=status)
        zone_add_btn.click(fn=add_zone_files, inputs=zone_upload, outputs=[zone_status, zone_upload])

        submit_outputs = [chatbot, question, detail, zone_status]
        ask_btn.click(fn=ask, inputs=[zone_enabled, kb, question, chatbot], outputs=submit_outputs)
        question.submit(fn=ask, inputs=[zone_enabled, kb, question, chatbot], outputs=submit_outputs)

        def _clear():
            return [], "", "_尚未提问。"

        clear_btn.click(fn=_clear, inputs=[], outputs=[chatbot, question, detail])

    return demo


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="最小 RAG 的 Gradio 可视化界面（问题专区优先）")
    parser.add_argument("--port", type=int, default=7860, help="监听端口，默认 7860")
    parser.add_argument("--no-browser", action="store_true", help="启动后不自动打开浏览器")
    args = parser.parse_args()

    demo = build_ui()
    demo.queue()
    demo.launch(
        server_name="127.0.0.1",
        server_port=args.port,
        inbrowser=not args.no_browser,
    )
