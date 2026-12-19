"""示例工具定义（保持原有 Tools / sum_scores 不变）。"""

Tools = [
    {
        "type": "function",
        "function": {
            "name": "sum_scores",
            "description": "计算分数总和。",
            "parameters": {
                "type": "object",
                "properties": {
                    "scores": {
                        "type": "object",
                        "description": "分数字典，键为科目，值为分数列表。",
                        "additionalProperties": {
                            "type": "array",
                            "items": {"type": "number"}
                        }
                    }
                },
                "required": ["scores"]
            }
        }
    }
]


def sum_scores(scores: dict) -> list[dict]:
    """计算分数总和。"""
    score = [sum(scores[i]) for i in scores]
    sum_score = sum(score)
    return score,sum_score
