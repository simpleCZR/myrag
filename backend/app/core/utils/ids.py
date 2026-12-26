"""确定性 id（红线 11）：同 (doc_id, kind, 偏移, 内容) 永远得到同一个 id。
重跑、重试、补偿都是同 id 再写一次，不会产生重复行或重复向量。"""
import hashlib


def deterministic_id(*parts: str) -> str:
    # \x00 分隔：避免 ("a", "bc") 和 ("ab", "c") 拼出同一串
    h = hashlib.sha1("\x00".join(parts).encode(), usedforsecurity=False).hexdigest()
    return h[:32]
