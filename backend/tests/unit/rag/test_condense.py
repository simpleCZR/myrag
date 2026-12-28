"""condense（1-6）UT：无历史不调模型；JSON 正常改写；异常/超时/不合契约一律回退原问题。"""
import asyncio
import json

from app.core.rag.question_transform import condense_query

HISTORY = (("年假申请流程是什么", "先在 OA 系统的休假管理模块填写申请单，由直属主管审批。"),)
FOLLOWUP = "它需要提前多久提交？"


class StubLLM:
    def __init__(self, reply: str = "", *, error: Exception | None = None, delay: float = 0.0):
        self.reply, self.error, self.delay, self.messages = reply, error, delay, None

    async def chat_stream(self, messages, **kw):
        self.messages = messages
        if self.error is not None:
            raise self.error
        if self.delay:
            await asyncio.sleep(self.delay)
        for i in range(0, len(self.reply), 5):
            yield self.reply[i:i + 5]


def test_no_history_passthrough():
    llm = StubLLM(reply='{"query": "不该被用到"}')
    assert asyncio.run(condense_query(FOLLOWUP, (), llm)) == (FOLLOWUP, None)
    assert llm.messages is None


def test_rewrites_followup_with_history():
    llm = StubLLM(reply=json.dumps({"query": "年假申请需要提前多久提交？"}, ensure_ascii=False))
    assert asyncio.run(condense_query(FOLLOWUP, HISTORY, llm)) == ("年假申请需要提前多久提交？", None)
    assert FOLLOWUP in llm.messages[-1]["content"] and HISTORY[0][0] in llm.messages[-1]["content"]


def test_json_in_code_fence():
    llm = StubLLM(reply='```json\n{"query": "年假有多少天？"}\n```')
    assert asyncio.run(condense_query("有几天？", HISTORY, llm)) == ("年假有多少天？", None)


def test_error_falls_back():
    q, reason = asyncio.run(condense_query(FOLLOWUP, HISTORY, StubLLM(error=RuntimeError("boom"))))
    assert q == FOLLOWUP and reason == "condense_failed: RuntimeError: boom"


def test_timeout_falls_back():
    q, reason = asyncio.run(condense_query(FOLLOWUP, HISTORY, StubLLM(reply='{"query": "x"}', delay=1.0),
                                           timeout=0.05))
    assert q == FOLLOWUP and reason == "condense_failed: 超时 0.05s"


def test_bad_output_falls_back():
    for reply in ("年假需要提前三个工作日提交。", '{"query": ""}', '{"query": "很" * 300}', "[]"):
        q, reason = asyncio.run(condense_query(FOLLOWUP, HISTORY, StubLLM(reply=reply)))
        assert q == FOLLOWUP and reason == "condense_failed: 输出不合契约", reply