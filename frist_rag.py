"""兼容入口：RAG 实现已迁移到 `rag` 包。

推荐使用：
    import rag
    from rag import get_model, load_file_index, generate_answer

命令行仍可运行：
    python frist_rag.py [path]
"""

from rag import *  # noqa: F401,F403
from rag import __all__ as _PACKAGE_ALL
from rag.cli import main

__all__ = [*_PACKAGE_ALL, "main"]

if __name__ == "__main__":
    main()
