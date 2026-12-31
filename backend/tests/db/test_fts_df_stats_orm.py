"""fts_df_stats 的列 / 主键 / 非空约束在 ORM 元数据里（与迁移 c9f1d3e6a8b2 对账），不依赖数据库。"""
import app.core.db.models  # noqa: F401
from app.core.db.base import Base


def test_fts_df_stats_columns_key_and_constraint() -> None:
    table = Base.metadata.tables["fts_df_stats"]
    assert [c.name for c in table.columns] == ["tenant_id", "ndoc_total", "df", "built_at", "stale"]
    assert [c.name for c in table.primary_key.columns] == ["tenant_id"]
    assert table.c.tenant_id.type.length == 64 and not table.c.ndoc_total.nullable and not table.c.df.nullable
    assert table.c.built_at.server_default is not None and table.c.stale.server_default is not None
    chk = [c for c in table.constraints if "chk_tenant_id_not_empty" in (getattr(c, "name", None) or "")]
    assert len(chk) == 1
