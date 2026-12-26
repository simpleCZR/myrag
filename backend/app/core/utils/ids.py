"""确定性 id（红线 11）：同 (doc_id, kind, 偏移, 内容) 永远得到同一个 UUID。
重跑、重试、补偿都是同 id 再写一次，不会产生重复行或重复向量。"""
import uuid

# 项目私有命名空间：固定值，改了等于所有历史 id 作废
_NS = uuid.UUID("4f2c9d7e-3b1a-4e8f-9c6d-2a5b7e8f1c03")


def deterministic_uuid(*parts: str) -> uuid.UUID:
    # \x00 分隔：避免 ("a", "bc") 和 ("ab", "c") 拼出同一串
    return uuid.uuid5(_NS, "\x00".join(parts))


def deterministic_id(*parts: str) -> str:
    """字符串形式的确定性 id（对象存储 key 等非数据库列用）。"""
    return str(deterministic_uuid(*parts))
