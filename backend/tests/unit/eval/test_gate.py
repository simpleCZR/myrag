"""放行闸三态：过 / 不过（召回低）/ 无法判定（样本少、失败率高、无召回、k≠5）；退出码 0/1/2；阈值边界含等号。"""

from app.core.eval.gate import gate
from app.core.eval.runner import EvalReport, ItemResult


def item(i: int, recall: float | None, *, failed: bool = False) -> ItemResult:
    return ItemResult(f"q{i}", "q", ("t",), recall, None, recall, False, (),
                      "RetrievalUnavailable: x" if failed else None)


def mk(recalls: list[float | None], *, failed: int = 0, k: int = 5) -> EvalReport:
    items = [item(i, r) for i, r in enumerate(recalls)] + [item(1000 + i, None, failed=True) for i in range(failed)]
    return EvalReport(k, tuple(items), {"k": k})


def test_pass_or_fail_on_recall_with_inclusive_boundary():
    v = gate(mk([1.0] * 60))
    assert v.passed is True and v.reasons == () and v.code == 0
    v = gate(mk([0.5] * 60))
    assert v.passed is False and v.reasons == ("Recall@5 0.500 < 0.85",) and v.code == 1
    assert gate(mk([0.85] * 60)).passed is True  # 含等号
    assert gate(mk([0.87] * 60), min_recall=0.9).passed is False  # 0.87 passes 0.85, fails 0.9: threshold is injectable


def test_small_sample_is_inconclusive_not_fail():
    v = gate(mk([1.0] * 10))
    assert v.passed is None and v.reasons == ("样本不足：n=10 < 60",) and v.code == 2
    assert gate(mk([1.0] * 10), min_n=0).passed is True  # --allow-small：只跳过样本量
    assert gate(mk([0.5] * 10), min_n=0).passed is False


def test_high_failure_rate_is_infrastructure_not_poor_recall():
    v = gate(mk([1.0] * 54, failed=6))  # 10% 失败 > 5% 允许
    assert v.passed is None and v.reasons[0].startswith("检索失败率过高：6/60")
    assert gate(mk([1.0] * 57, failed=3)).passed is True  # 5% 刚好允许（含等号）
    v = gate(mk([0.5] * 54, failed=6))
    assert v.passed is None and len(v.reasons) == 2  # 召回低也只作参考，仍是无法判定


def test_no_recall_and_wrong_k_are_inconclusive():
    v = gate(mk([], failed=60))  # 全失败：失败率高 + 无可判定召回
    assert v.passed is None and v.reasons[0].startswith("检索失败率过高：60/60") and v.reasons[1].startswith("没有可判定")
    unlabelled = EvalReport(5, tuple(ItemResult(f"q{i}", "q", ("t",), None, 1.0, None, False, (), None) for i in range(60)), {})
    assert gate(unlabelled).reasons == ("没有可判定的召回：条目都没标 chunk 或都没拿到结果",)  # ok 但没标 chunk
    v = gate(mk([1.0] * 60, k=3))
    assert v.passed is None and v.reasons[0].startswith("阈值按 Recall@5 标定，本次 k=3")
