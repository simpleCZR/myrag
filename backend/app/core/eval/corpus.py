"""合成评测语料（10-1 ⑥）：先把链路跑通用。确定性——同参数同字节。

每篇主题文档 = 标题 + 一条带唯一词元的事实句（就是锚点）+ 三段无数字的干扰文字；另配纯干扰文档（同话题）。
同一事实句出两条 query：keyword（带唯一词元，专测 FTS 路）和 semantic（只说主语和事项，测语义路）。
主语 6 × 事项 10，30 篇内组合不重复 → semantic 的答案唯一。
合成语料上的召回只证明链路通（fake 底座的语义向量是随机的）；⑤ 校准阈值要换真语料、人工标注。"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

TOPICS = [  # (事项, 单位, 基准值, 步长)：值按文档序号确定，同事项的不同文档不同值
    ("差旅住宿费上限", "元", 300, 7), ("年假天数", "天", 5, 1), ("试用期长度", "个月", 1, 1),
    ("会议室最大人数", "人", 8, 3), ("密码更换周期", "天", 60, 5), ("报销审批时限", "个工作日", 2, 1),
    ("设备借用期限", "天", 14, 2), ("培训补贴上限", "元", 500, 11), ("加班餐补", "元", 20, 1),
    ("远程办公申请提前量", "个工作日", 1, 1),
]
SUBJECTS = ("研发部员工", "外包人员", "实习生", "远程办公人员", "新入职员工", "项目经理")
FILLER = (  # 干扰段：和话题相关但没有数字；chunk 边界怎么切都不影响锚点句的完整性
    "背景说明：本节介绍该事项的适用范围与基本原则，具体数值以事实句为准，历史版本的做法不再沿用。",
    "流程说明：申请人先在系统里提交表单，直属主管确认后进入下一环节；材料不全时会被退回补充。",
    "附则：本说明由行政部门负责解释，与其它制度冲突时以最新发布版本为准，定期复核一次。",
)


def _fact(tok: str, subject: str, topic: str, value: int, unit: str) -> str:
    return f"{tok} 对应的规则：{subject}的{topic}为 {value} {unit}，适用于本条款列明的全部情形。"


def _paragraphs(title: str, fact: str | None, topic: str) -> list[str]:
    body = [f"## {title}", "", f"本节讨论{topic}。以下文字用于评测语料的合成，内容自洽、不含真实信息。", ""]
    if fact is not None:
        body += [fact, ""]
    body += [p + f"（{topic}）" for p in FILLER]
    return body


def write_corpus(dir_: Path, *, tenant: str = "t-eval", kb: str = "评测语料库（合成）",
                 n_docs: int = 30, n_noise: int = 30, spec_path: Path | None = None) -> dict:
    """写 dir_/synthetic/*.txt 和 dir_/golden_spec.yaml，返回摘要。n_docs 取 30 时主语×事项不重复。"""
    out = dir_ / "synthetic"
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("*.txt"):
        old.unlink()
    items: list[dict] = []
    for i in range(n_docs):
        topic, unit, base, step = TOPICS[i % len(TOPICS)]
        subject = SUBJECTS[i % len(SUBJECTS)]
        value = base + (i // len(TOPICS) + 1) * step
        tok = f"synctok{i:04d}"
        fact = _fact(tok, subject, topic, value, unit)
        name = f"syn_{i:04d}.txt"
        text = "\n\n".join(_paragraphs(f"制度 {i:04d}：{topic}", fact, topic)) + "\n"
        (out / name).write_text(text, encoding="utf-8", newline="\n")
        items.append({"id": f"kw-{i:04d}", "query": f"{tok} 的{topic}是多少？", "doc": name,
                      "anchors": [fact], "tags": ["keyword"], "route": "rag", "note": ""})
        items.append({"id": f"sem-{i:04d}", "query": f"{subject}的{topic}是多少？", "doc": name,
                      "anchors": [fact], "tags": ["semantic"], "route": "rag", "note": ""})
    for i in range(n_noise):
        topic = TOPICS[i % len(TOPICS)][0]
        text = "\n\n".join(_paragraphs(f"参考 {i:04d}：{topic}", None, topic)) + "\n"
        (out / f"noise_{i:04d}.txt").write_text(text, encoding="utf-8", newline="\n")
    spec_path = spec_path or (dir_ / "golden_spec.yaml")  # 语料是生成物（忽略）；标注是事实源（提交）
    header = "# 合成语料自动生成（app/core/eval/corpus.py）；真语料请人工标注，格式见 app/core/eval/build_golden.py\n"
    spec_path.write_text(header + yaml.safe_dump({"tenant": tenant, "kb": kb, "items": items},
                                                allow_unicode=True, sort_keys=False, width=200),
                         encoding="utf-8", newline="\n")
    return {"dir": str(out), "docs": n_docs, "noise": n_noise, "items": len(items), "spec": str(spec_path)}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m app.core.eval.corpus", description="生成合成评测语料和对应的 golden_spec.yaml")
    p.add_argument("--out", type=Path, default=Path("eval/corpus"))
    p.add_argument("--spec", type=Path, default=Path("eval/golden_spec.yaml"))
    p.add_argument("--tenant", default="t-eval")
    p.add_argument("--kb", default="评测语料库（合成）")
    p.add_argument("--n-docs", type=int, default=30)
    p.add_argument("--n-noise", type=int, default=30)
    a = p.parse_args(argv)
    r = write_corpus(a.out, spec_path=a.spec, tenant=a.tenant, kb=a.kb, n_docs=a.n_docs, n_noise=a.n_noise)
    print(f"docs={r['docs']} noise={r['noise']} items={r['items']} -> {r['dir']}  spec={r['spec']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
