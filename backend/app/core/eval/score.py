"""评测入口（10-1 ④）：python -m app.core.eval.score --tenant <id> [--golden … --k 5 --out … --min-recall .85 --min-n 60 --allow-small]

装配走 build_retriever(tenant_id)——和生产 knowledge_search 同一条链。capability_report() 跑前跑后各取一次：
跑前看 configured / not configured，跑后看 ok / missing:原因——分清「rerank 没发生是关了还是装不上」。
退出码：0 过 / 1 不过 / 2 无法判定或用法错误（评测集坏、装配失败）。retriever_factory / capability_report_fn 是测试缝。"""

from __future__ import annotations

import argparse
import asyncio
import sys
from collections.abc import Callable, Mapping
from datetime import datetime, timezone
from pathlib import Path

from app.core.db import dispose_engine, init_engine
from app.core.eval.gate import GateVerdict, gate
from app.core.eval.golden import GoldenSetError, load_golden
from app.core.eval.runner import EvalReport, run_golden

BACKEND_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_GOLDEN = BACKEND_ROOT / "eval" / "golden_set.jsonl"
DEFAULT_OUT = BACKEND_ROOT / "eval" / "reports"
EXIT_PASS, EXIT_FAIL, EXIT_INCONCLUSIVE = 0, 1, 2


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m app.core.eval.score", description="跑 golden_set，写报告 JSON，按放行闸给退出码")
    p.add_argument("--tenant", required=True, help="评测集 kb_ids 所属租户（FTS 路走 RLS 会话）")
    p.add_argument("--golden", type=Path, default=DEFAULT_GOLDEN, help="评测集 jsonl")
    p.add_argument("--k", type=int, default=5, help="阈值按 Recall@5 标定，改了闸只能给「无法判定」")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT, help="报告目录，每次一个 golden_<UTC>.json")
    p.add_argument("--min-recall", type=float, default=0.85)
    p.add_argument("--min-n", type=int, default=60)
    p.add_argument("--allow-small", action="store_true", help="跳过样本量检查：仅供参考，不算放行")
    return p


def write_report(report: EvalReport, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}"
    path = out_dir / f"golden_{stamp}.json"
    n = 2
    while path.exists():  # same-second runs never overwrite: golden_<utc>_2.json, _3 ...
        path = out_dir / f"golden_{stamp}_{n}.json"
        n += 1
    path.write_text(report.to_json() + "\n", encoding="utf-8", newline="\n")
    return path


def _fmt(v: float | None, pct: bool = False) -> str:
    if v is None:
        return "n/a"
    return f"{v:.1%}" if pct else f"{v:.3f}"


def print_summary(report: EvalReport, verdict: GateVerdict) -> None:
    def line(name: str, s: dict) -> None:
        cells = (f"n={s['n']}", f"fail={s['failed']}",
                 f"R@{report.k}(chunk)={_fmt(s['recall_chunk'], True)}", f"R(doc)={_fmt(s['recall_doc'], True)}",
                 f"MRR={_fmt(s['mrr_chunk'])}", f"degraded={_fmt(s['degraded_rate'], True)}",
                 f"rerank={_fmt(s['rerank_rate'], True)}", f"route={_fmt(s['route_accuracy'], True)}")
        print(f"{name:<10} " + "  ".join(cells))

    line("OVERALL", report.summary())
    for t in report.tags():
        line(t, report.summary(t))
    label = {True: "PASS", False: "FAIL", None: "INCONCLUSIVE"}[verdict.passed]
    print(f"gate: {label}")
    for r in verdict.reasons:
        print(f"  - {r}")


def main(argv: list[str] | None = None, *,
         retriever_factory: Callable[[str], object | None] | None = None,
         capability_report_fn: Callable[[], Mapping[str, str]] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        items = load_golden(args.golden)
    except GoldenSetError as e:  # 评测集坏了就不该装配：先于任何 provider 实例化
        print(f"评测集错误：{e}", file=sys.stderr)
        return EXIT_INCONCLUSIVE
    except OSError as e:
        print(f"读不到评测集：{e}", file=sys.stderr)
        return EXIT_INCONCLUSIVE
    if retriever_factory is None or capability_report_fn is None:
        from app.core.rag.assembly import build_retriever  # 延迟导入：装配链拉 settings/PG，--help 不该触发
        from app.core.models.factory import capability_report
        retriever_factory = retriever_factory or build_retriever
        capability_report_fn = capability_report_fn or capability_report
    caps_before = dict(capability_report_fn())
    retriever = retriever_factory(args.tenant)
    if retriever is None:
        print(f"检索器装配失败（tenant={args.tenant}）capability: {caps_before}", file=sys.stderr)
        return EXIT_INCONCLUSIVE
    meta = {"tenant_id": args.tenant, "capabilities_before": caps_before}
    # CLI 不经 lifespan：引擎要自己建，并在同一个循环里销毁（asyncpg 连接绑定创建它的循环）
    init_engine()

    async def _run() -> EvalReport:
        try:
            return await run_golden(retriever, items, k=args.k, meta=meta)
        finally:
            await dispose_engine()

    report = asyncio.run(_run())
    report.meta["capabilities"] = dict(capability_report_fn())  # 跑完再取：实例已建 → ok，装不上 → missing:原因
    verdict = gate(report, min_recall=args.min_recall, min_n=0 if args.allow_small else args.min_n)
    path = write_report(report, args.out)
    print_summary(report, verdict)
    print(f"report: {path}")
    return verdict.code


if __name__ == "__main__":
    sys.exit(main())
