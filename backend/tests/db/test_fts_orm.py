"""FTS 列与索引在 ORM 元数据里定义（M02），不依赖数据库。"""

from sqlalchemy.dialects.postgresql import TSVECTOR

from app.core.db import models  # noqa: F401 registers all tables
from app.core.db.base import Base


def test_fts_column_and_index_present() -> None:
    table = Base.metadata.tables["chunks"]

    tsv = table.c.tsv
    assert isinstance(tsv.type, TSVECTOR)
    assert tsv.computed is not None
    assert "to_tsvector" in str(tsv.computed.sqltext)
    assert "kind = 'child'" in str(tsv.computed.sqltext)   # 父块不进 FTS

    gin = [
        ix
        for ix in table.indexes
        if ix.name == "ix_chunks_tsv"
        and ix.dialect_options["postgresql"].get("using") == "gin"
    ]
    assert len(gin) == 1
    assert [c.name for c in gin[0].columns] == ["tsv"]
