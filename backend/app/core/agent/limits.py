"""循环边界（§3.5.3，红线 26）。默认值以 settings.agent 为准，这里只放公式。"""
from __future__ import annotations


def recursion_limit(max_steps: int) -> int:
    """每步最多含 agent + approve + tool 三个节点，另留 session/finalize/memory 余量。默认 5 步 → 21。"""
    return 3 * max_steps + 6


def must_finalize(steps: int, max_steps: int) -> bool:
    """一次工具往返计 1 步；步数触顶走 finalize_node，不是错误。"""
    return steps >= max_steps
