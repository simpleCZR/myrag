"""指标口径：手算用例——截 k、去重不占名次、MRR 首个相关、路由跳过未标注、分母为空返回 None。"""

import pytest

from app.core.eval.metrics import mean, mrr_at_k, recall_at_k, route_accuracy


def test_recall_counts_only_top_k():
    assert recall_at_k(["a", "b", "c"], {"b", "d"}, 2) == 0.5
    assert recall_at_k(["a", "b", "c"], {"b", "d"}, 5) == 0.5
    assert recall_at_k(["x"], {"a"}, 1) == 0.0


def test_duplicate_hits_count_once_and_do_not_occupy_ranks():
    assert recall_at_k(["a", "a", "b", "c"], {"a", "b", "c"}, 2) == pytest.approx(2 / 3)  # 不去重会是 1/3
    assert mrr_at_k(["a", "a", "b"], {"b"}, 2) == 0.5  # 不去重 b 掉出前 k，会是 0


def test_mrr_is_reciprocal_rank_of_first_relevant():
    assert mrr_at_k(["a", "b", "c"], {"b"}, 5) == 0.5
    assert mrr_at_k(["a", "b", "c"], {"d"}, 5) == 0.0
    assert mrr_at_k(["a", "b", "c"], {"c"}, 3) == pytest.approx(1 / 3)


def test_metrics_reject_bad_arguments():
    for k in (0, -1, True, 1.0):
        with pytest.raises(ValueError, match="k 必须"):
            recall_at_k(["a"], {"a"}, k)
    with pytest.raises(ValueError, match="relevant"):
        mrr_at_k(["a"], set(), 1)
    with pytest.raises(ValueError, match="长度"):
        route_accuracy(["rag"], ["rag", "rag"])


def test_route_accuracy_skips_unlabelled_and_mean_ignores_none():
    assert route_accuracy(["rag", None, "chitchat"], ["rag", "agent", "rag"]) == 0.5
    assert route_accuracy([None, None], ["rag", "rag"]) is None


def test_route_accuracy_skips_unpredicted():
    # 未提供 route_fn 时 predicted 全为 None：不进分母；分母为 0 返回 None
    assert route_accuracy(["rag", "rag", "rag"], ["rag", None, None]) == 1.0
    assert route_accuracy(["rag", "rag"], [None, None]) is None
    assert route_accuracy(["rag", "agent", "rag"], ["rag", None, "chitchat"]) == 0.5
    assert mean([0.5, None, 1.0]) == 0.75
    assert mean([]) is None
