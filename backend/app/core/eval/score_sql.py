"""评测入口（MB-5）：python -m app.core.eval.score_sql [--golden … --llm-role … --min-exact .9 --min-n 13 --allow-small --out …]

装配与生产同一条链：factory.get_chat_model(text2sql.llm_role) + query.generate_sql。不碰 PG、不查登记——表来自评测项。
先校验评测集再装模型（评测集坏了就不该实例化 provider）。
放行闸（gate_sql）：样本量不足 → 无法判定；有系统故障 → 无法判定（先修系统再谈生成质量）；否则看 exact ≥ min-exact。
退出码：0 过 / 1 不过 / 2 无法判定或用法错误。model_factory 是测试缝。"""

from __future__ import annotations

import argparse
import asyncio
import sys
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

from app.core.eval.golden_sql import GoldenSqlError, load_golden_sql
from app.core.eval.runner_sql import EvalSqlReport, run_golden_sql



def _model_name(model) -> str:
    """报告里记实际跑评测的模型：LangChain 的 model_name / model，再退到类名；桩模型也能记。"""
    return str(getattr(model, "model_name", None) or getattr(model, "model", None) or type(model).__name__)



BACKEND_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_GOLDEN = BACKEND_ROOT / "eval" / "golden_sql.jsonl"
DEFAULT_OUT = BACKEND_ROOT / "eval" / "reports"
EXIT_PASS, EXIT_FAIL, EXIT_INCONCLUSIVE = 0, 1, 2


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m app.core.eval.score_sql", description="跑 golden_sql，写报告 JSON，按放行闸给退出码")
    p.add_argument("--golden", type=Path, default=DEFAULT_GOLDEN, help="评测集 jsonl")
    p.add_argument("--llm-role", default=None, help="模型角色；默认取 text2sql.llm_role")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT, help="报告目录，每次一个 sql_.json")
    p.add_argument("--min-exact", type=float, default=0.9)
    p.add_argument("--min-n", type=int, default=13)
    p.add_argument("--allow-small", action="store_true", help="跳过样本量检查：仅供参考，不算放行")
    return p


def write_report(report: EvalSqlReport, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}"
    path = out_dir / f"sql_{stamp}.json"
    n = 2
    while path.exists():
        path = out_dir / f"sql_{stamp}_{n}.json"
        n += 1
    path.write_text(report.to_json() + "\n", encoding="utf-8", newline="\n")
    return path


def gate_sql(report: EvalSqlReport, *, min_exact: float, min_n: int) -> tuple[bool | None, list[str]]:
    """True 过 / False 不过 / None 无法判定，外加给入读的理由。"""
    s = report.summary()
    reasons: list[str] = []
    if s["n"] < min_n:
        reasons.append(f"样本量 {s['n']} < {min_n}——无法判定（--allow-small 可跳过，但不算放行）")
        return None, reasons
    if s["failed"]:
        reasons.append(f"系统故障 {s['failed']} 条——先修系统再谈生成质量")
        return None, reasons
    if s["exact"] is None:
        reasons.append("没有一条拿到生成结果——无法判定")
        return None, reasons
    passed = s["exact"] >= min_exact
    reasons.append(f"exact={s['exact']:.3f} {'>=' if passed else '<'} {min_exact}；guard_pass={s['guard_pass']}；rejected={s['rejected']}")
    return passed, reasons


def _fmt(v: float | None) -> str:
    return "n/a" if v is None else f"{v:.1%}"


def print_summary(report: EvalSqlReport) -> None:
    def line(name: str, s: dict) -> None:
        print(f"{name:<10} " + "  ".join([f"n={s['n']}", f"fail={s['failed']}", f"rej={s['rejected']}",
                                           f"guard={_fmt(s['guard_pass'])}", f"exact={_fmt(s['exact'])}"]))
    line("OVERALL", report.summary())
    for t in report.tags():
        line(t, report.summary(t))


def main(argv: list[str] | None = None, *, model_factory: Callable[[str], object | None] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        items = load_golden_sql(args.golden)
    except GoldenSqlError as e:
        print(f"评测集错误：{e}", file=sys.stderr)
        return EXIT_INCONCLUSIVE
    except OSError as e:
        print(f"读不到评测集：{e}", file=sys.stderr)
        return EXIT_INCONCLUSIVE
    from app.core.config.settings import get_settings  # 延迟导入：--help 不该触发配置链
    cfg = get_settings().text2sql
    role = args.llm_role or cfg.llm_role
    if model_factory is None:
        from app.core.models import factory
        model_factory = factory.get_chat_model
    model = model_factory(role)
    if model is None:
        print(f"模型未配置（llm_role={role!r}）——无法判定", file=sys.stderr)
        return EXIT_INCONCLUSIVE
    from app.core.rag.tables.query import generate_sql

    async def generate(question: str, rows: list) -> tuple[str, str]:
        return await generate_sql(question, rows, model)

    meta = {"llm_role": role, "model": _model_name(model), "golden": str(args.golden)}
    report = asyncio.run(run_golden_sql(generate, items, max_rows=cfg.max_rows,
                                        statement_timeout_ms=cfg.statement_timeout_ms, meta=meta))
    report.meta["prompt_version"] = sorted({r.prompt_version for r in report.items if r.prompt_version})
    passed, reasons = gate_sql(report, min_exact=args.min_exact, min_n=0 if args.allow_small else args.min_n)
    path = write_report(report, args.out)
    print_summary(report)
    print(f"gate: { {True: 'PASS', False: 'FAIL', None: 'INCONCLUSIVE'}[passed] }")
    for r in reasons:
        print(f"  - {r}")
    print(f"report: {path}")
    return {True: EXIT_PASS, False: EXIT_FAIL, None: EXIT_INCONCLUSIVE}[passed]


if __name__ == "__main__":
    sys.exit(main())
