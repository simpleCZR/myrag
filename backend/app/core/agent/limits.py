"""循环边界（§3.5.3，红线 26）。默认值和 recursion_limit 都在 settings.agent；这里只放步数判顶。"""
from __future__ import annotations


def must_finalize(steps: int, max_steps: int) -> bool:
    """一次工具往返计 1 步；步数触顶走 finalize_node，不是错误。"""
    return steps >= max_steps
