"""多轮对话辅助：消息文本解析与追问补全。"""

import json
import re

from openai import OpenAI

from .config import CONTEXT_TURNS

def _message_text(content) -> str:
    """把对话消息的 content（字符串或 Gradio 内容块列表）转成纯文本。"""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                text = block.get("text") or block.get("content") or ""
                if isinstance(text, str):
                    parts.append(text)
        return "\n".join(parts)
    return str(content or "")


def _format_history(history: list | None, max_messages: int = CONTEXT_TURNS, max_chars: int = 400) -> str:
    """把最近若干条对话压成文本，供问题解析模型判断指代；助手回复过长时截断。"""
    if not history:
        return ""
    lines: list[str] = []
    for msg in list(history)[-max_messages:]:
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        if role not in ("user", "assistant"):
            continue
        text = _message_text(msg.get("content")).strip()
        if not text:
            continue
        if len(text) > max_chars:
            text = text[:max_chars] + "…"
        lines.append(f"{'用户' if role == 'user' else '助手'}：{text}")
    return "\n".join(lines)


def _looks_anaphoric(question: str) -> bool:
    """判断问题是否可能缺少主语/依赖上文（用于首轮没有历史时的追问判定）。"""
    q = (question or "").strip()
    if not q:
        return False
    core = re.sub(r"[\s，。？！?!,.、~～]", "", q)
    if len(core) <= 4:
        return True
    hints = ("它", "这个", "那个", "上述", "具体内容", "详细", "展开", "继续说", "还有呢", "呢")
    return len(core) <= 16 and any(h in q for h in hints)


def resolve_question(chat_model: "model", question: str, history: list | None) -> dict:
    """多轮问答的问题解析：把缺少主语的追问结合上文改写为独立问题；指代不明时输出追问。

    返回 {"type": "standalone"|"rewrite"|"clarify", "question": ...}：
    - standalone：原问题已完整独立；
    - rewrite：question 是补全主语后的独立问题（用于检索与生成）；
    - clarify：question 是给用户的简短追问（此时不检索、不生成，直接回复用户）。
    模型调用或解析失败时退回原问题，不影响正常问答。
    """
    question = (question or "").strip()
    standalone = {"type": "standalone", "question": question}
    history_text = _format_history(history)
    if not history_text and not _looks_anaphoric(question):
        return standalone

    system = (
        "你是多轮问答的问题解析器：只负责把用户最新问题结合对话历史补全，或指出无法理解需要追问；不要回答问题本身。\n"
        "根据【对话历史】判断【最新问题】：\n"
        '1) 最新问题本身完整独立（脱离历史也能理解）→ 输出 {"type":"standalone","question":"原问题"}；\n'
        '2) 最新问题缺少主语或指代不明（如“具体内容”“它呢”“展开说说”），但历史中有明确对应的对象/话题 → '
        '补全指代和省略，改写为可独立检索的完整问题，输出 {"type":"rewrite","question":"改写后的完整问题"}；\n'
        '3) 最新问题缺少主语或指代不明，且历史中没有对应对象、或对应多个对象无法确定 → '
        '输出 {"type":"clarify","question":"一句简短的中文追问，说明需要用户补充什么，可给出候选选项"}。\n'
        "注意：改写只补全主语与省略，不改变用户原意；只输出一个 JSON 对象，不要输出任何其他文字。"
    )
    user = f"【对话历史】\n{history_text or '（无）'}\n\n【最新问题】\n{question}"
    client = OpenAI(api_key=chat_model.model_key, base_url=chat_model.model_api, timeout=60, max_retries=1)
    try:
        response = client.chat.completions.create(
            model=chat_model.model_name,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        )
        raw = (response.choices[0].message.content or "").strip()
    except Exception:
        return standalone

    match = re.search(r"\{.*\}", raw, re.S)
    if not match:
        return standalone
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return standalone
    kind = data.get("type")
    text = str(data.get("question") or "").strip()
    if kind in ("standalone", "rewrite", "clarify") and text:
        if kind == "rewrite" and text == question:
            kind = "standalone"
        return {"type": kind, "question": text}
    return standalone
