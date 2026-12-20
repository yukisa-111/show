"""命令行入口。"""

import argparse
from pathlib import Path

from .config import (
    CONTEXT_TURNS,
    DATA_DIR,
    QUESTION_ZONE_DIR,
    QUESTION_ZONE_THRESHOLD,
    QUESTION_ZONE_TOP_K,
    SUPPORTED_SUFFIXES,
)
from .conversation import resolve_question
from .generation import generate_answer
from .store import (
    build_question_zone_index,
    cache_path_for,
    embed_question,
    get_model,
    list_knowledge_files,
    list_question_zone_files,
    load_file_index,
    score_index,
)

def choose_knowledge_file() -> Path:
    """启动时列出知识库目录下的知识库文件，让用户按序号选择。"""
    files = list_knowledge_files()
    if not files:
        raise SystemExit(f"知识库目录下没有可用文件（支持 {', '.join(sorted(SUPPORTED_SUFFIXES))}）: {DATA_DIR}")

    print("请选择知识库：")
    for idx, file in enumerate(files, start=1):
        try:
            label = file.relative_to(DATA_DIR).as_posix()
        except ValueError:
            label = str(file)
        cached = " · 已缓存向量" if cache_path_for(file).exists() else " · 首次使用将自动向量化"
        print(f"  [{idx}] {label}（{file.stat().st_size / 1024:.1f} KB{cached}）")

    while True:
        try:
            choice = input(f"输入序号 1-{len(files)}（直接回车选 1）：").strip()
        except EOFError:
            raise SystemExit("未选择知识库，已退出。")
        if not choice:
            return files[0]
        if choice.isdigit() and 1 <= int(choice) <= len(files):
            return files[int(choice) - 1]
        print(f"无效选择，请输入 1-{len(files)} 之间的数字。")


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(
        description="最小 RAG：读取 txt/md/pdf/docx 文本 → 切块 → 向量化 → 检索 → 带引用回答"
    )
    parser.add_argument(
        "path",
        nargs="?",
        default=None,
        help="输入文件，支持 .txt/.md/.pdf/.docx；不传则启动时在菜单里选 data/repository 下的知识库",
    )
    parser.add_argument(
        "--no-question-zone",
        action="store_true",
        help="禁用问题专区（问题专区默认启用：每次提问先检索问题专区，再结合当前知识库回答）",
    )
    args = parser.parse_args(argv)

    if args.path:
        source = Path(args.path.strip().strip('"').strip("'")).expanduser()
    else:
        source = choose_knowledge_file()

    embed_model = get_model("qwen3.7-text-embedding-flash")
    try:
        index, meta = load_file_index(embed_model, source)
    except (FileNotFoundError, ValueError, RuntimeError, OSError) as exc:
        print(f"读取或向量化失败: {exc}")
        raise SystemExit(1)
    mode = "缓存命中（跳过文本提取与切块）" if meta["from_cache"] else "本次新建向量"
    print(f"当前知识库: {source.name} | 文本 {meta['chars']} 字 | {meta['chunks']} 块 | 索引: {mode}")

    zone_index: list[dict] = []
    if args.no_question_zone:
        print("问题专区: 已禁用（--no-question-zone）")
    elif not list_question_zone_files():
        print(f"问题专区: 已启用（默认），但 {QUESTION_ZONE_DIR} 下暂无文件")
    else:
        try:
            zone_index = build_question_zone_index(embed_model)
            zone_sources = sorted({h["source"] for h in zone_index})
            print(
                f"问题专区: 已启用（默认） | {len(zone_sources)} 个文件: {', '.join(zone_sources)}"
                f" | {len(zone_index)} 块"
            )
        except Exception as exc:
            print(f"⚠️ 问题专区加载失败，本次仅用所选知识库回答: {exc}")

    chat_model = get_model("deepseek-flash")

    history: list[dict] = []
    print("输入问题开始提问（支持接上文的追问），直接回车（空行）退出。")
    while True:
        try:
            question = input("\n请输入问题：").strip()
        except EOFError:
            question = ""
        if not question:
            print("已退出。")
            break

        try:
            # 多轮解析：结合上文补全无主语追问；无法确定指代时直接追问用户
            resolved = resolve_question(chat_model, question, history)
            if resolved["type"] == "clarify":
                clarify = resolved["question"]
                print("追问:", clarify)
                history.extend(
                    [
                        {"role": "user", "content": question},
                        {"role": "assistant", "content": clarify},
                    ]
                )
                history = history[-CONTEXT_TURNS:]
                continue
            search_question = resolved["question"]
            if resolved["type"] == "rewrite":
                print("结合上文理解为:", search_question)

            q_vec = embed_question(embed_model, search_question)
            zone_hits = (
                score_index(zone_index, q_vec, QUESTION_ZONE_TOP_K, QUESTION_ZONE_THRESHOLD)
                if zone_index
                else []
            )
            hits = score_index(index, q_vec)
            zone_texts = {h["text"].strip() for h in zone_hits}
            hits = [h for h in hits if h["text"].strip() not in zone_texts]

            if zone_index:
                zone_summary = " / ".join(
                    f"[{h['id']}·{h.get('source', '')}"
                    f"{'·p' + str(h['page']) if h.get('page') is not None else ''}] {h['score']:.3f}"
                    for h in zone_hits
                )
                print("问题专区检索:", zone_summary or "无（低于阈值）")
            summary = " / ".join(
                f"[{h['id']}{'·p' + str(h['page']) if h.get('page') is not None else ''}] {h['score']:.3f}"
                for h in hits
            )
            print("知识库检索:", summary or "无（低于阈值）")
            answer = generate_answer(chat_model, search_question, hits, zone_hits=zone_hits)
            print("回答:", answer)
            history.extend(
                [
                    {"role": "user", "content": question},
                    {"role": "assistant", "content": answer},
                ]
            )
            history = history[-CONTEXT_TURNS:]
        except Exception as exc:  # 单次提问失败不退出循环，可继续问下一个问题
            print(f"调用失败（{type(exc).__name__}）: {exc}")
