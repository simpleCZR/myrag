"""tenant_ctx 的单元测试：纯内存，不连库。"""

import pytest

from app.core.db.tenant_ctx import _stamp, clear_tenant, current_tenant, set_tenant
from app.core.rag.retriever.fts import request_scope

class _Obj:
    def __init__(self, tenant_id=None):
        self.tenant_id = tenant_id


@pytest.fixture(autouse=True)
def _reset():
    yield
    clear_tenant()


@pytest.mark.parametrize("bad", ["", "   ", "\n", None, 123])
def test_set_tenant_rejects_empty_or_non_str(bad):
    with pytest.raises(ValueError, match="non-empty"):
        set_tenant(bad)


def test_set_tenant_then_current_tenant():
    set_tenant("t1")
    assert current_tenant() == "t1"


def test_current_tenant_unset():
    with pytest.raises(RuntimeError, match="not set"):
        current_tenant()


def test_stamp_fills_new_object():
    set_tenant("t1")
    obj = _Obj()
    _stamp(obj)
    assert obj.tenant_id == "t1"


def test_stamp_rejects_mismatch():
    set_tenant("t1")
    with pytest.raises(ValueError, match="tenant mismatch"):
        _stamp(_Obj("t2"))


def test_stamp_without_context():
    with pytest.raises(RuntimeError, match="without tenant context"):
        _stamp(_Obj())

def test_request_scope_requires_tenant_context():
    with pytest.raises(RuntimeError, match="not set"):
        request_scope()


def test_request_scope_with_tenant_does_not_raise():
    set_tenant("t1")
    request_scope()
