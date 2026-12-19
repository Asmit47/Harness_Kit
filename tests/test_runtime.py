import asyncio
import importlib

import pytest
from langchain_core.messages import AIMessage

from harness_kit import Limits, ModelReply, ResearchConfig, ResearchHarness, SearchHit
from harness_kit.runtime import Execution, Halt, as_model, run_sync
from harness_kit.research import Queries


class Chat:
    def with_structured_output(self, schema, include_raw):
        assert include_raw and "properties" in schema
        return self

    async def ainvoke(self, messages):
        assert '"question": "when?"' in messages[-1].content
        return {
            "raw": AIMessage(
                content="",
                usage_metadata={"input_tokens": 4, "output_tokens": 2, "total_tokens": 6},
            ),
            "parsed": {"queries": ["date"]},
        }


async def test_chat_native_and_meta():
    execution = Execution(Limits(model_calls=3, seconds=2, tool_calls=0, reported_token_limit=5))
    reply = await execution.ask(as_model(Chat()), "call", Queries, "query", {"question": "when?"})
    assert reply.queries == ["date"]
    assert (execution.metrics.input_tokens, execution.metrics.output_tokens) == (4, 2)
    with pytest.raises(Halt, match="token_limit"):
        await execution.ask(as_model(Chat()), "call", Queries, "query", {"question": "when?"})


async def test_chat_without_structured_support():
    class Plain(Chat):
        def with_structured_output(self, *args, **kwargs):
            raise NotImplementedError

        async def ainvoke(self, messages):
            assert "Return only JSON" in messages[0].content
            return AIMessage(content='{"queries": ["date"]}')

    execution = Execution(Limits(model_calls=3, seconds=2, tool_calls=0))
    reply = await execution.ask(as_model(Plain()), "call", Queries, "query", {})
    assert reply.queries == ["date"] and execution.metrics.input_tokens is None


async def test_rejects_context_and_output_overflow():
    execution = Execution(
        Limits(model_calls=2, tool_calls=0, seconds=2, context_chars=550, output_chars=550)
    )
    with pytest.raises(Halt, match="context_limit"):
        await execution.ask(lambda _: {}, "test", Queries, "test", {"text": "a" * 1200})
    assert execution.metrics.model_calls == 0
    with pytest.raises(Halt, match="invalid_output"):
        await execution.ask(lambda _: ModelReply(value="x" * 600), "test", Queries, "test", {})
    assert execution.metrics.model_calls == 1


async def test_parallel_search_concurrency():
    running = 0
    peak = 0

    def model(req):
        if req.stage == "research.plan":
            return {"queries": ["a", "b", "c", "d"]}
        return {"claims": [], "conflicts": [], "gaps": ["not found"]}

    async def search(query):
        nonlocal running, peak
        running += 1
        peak = max(peak, running)
        await asyncio.sleep(0.01)
        running -= 1
        return [SearchHit(title=query, url=f"https://test.example/{query}", text=query)]

    result = await ResearchHarness(model, search, ResearchConfig(concurrency=2)).arun("Query")
    assert peak == 2 and result.metrics.tool_calls == 4


async def test_sync_wrapper_rejects_active_event_loop():
    with pytest.raises(RuntimeError, match="async"):
        run_sync(lambda: asyncio.sleep(0))


@pytest.mark.parametrize("module", ["personal", "research", "extraction", "review"])
def test_public_module_imports(module):
    importlib.import_module(f"harness_kit.{module}")
