from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from elynt.core.models import Memory
from elynt.memory import (
    InMemoryMemoryStore,
    LexicalMemoryRanker,
    SQLiteMemoryStore,
)
from elynt.memory.ranking import query_terms


@pytest.mark.asyncio
async def test_relevance_ranking_is_consistent_and_scope_safe(tmp_path):
    now = datetime.now(UTC)
    records = [
        Memory(scope="a", content="Python", created_at=now),
        Memory(
            scope="a",
            content="Python versions include Python 3.12 and FastAPI.",
            created_at=now - timedelta(days=2),
        ),
        Memory(scope="a", content="FastAPI only", created_at=now - timedelta(days=1)),
        Memory(scope="b", content="Python FastAPI", created_at=now),
    ]
    stores = [InMemoryMemoryStore(), SQLiteMemoryStore(tmp_path / "mem.db")]
    for store in stores:
        for item in records:
            await store.save(item)
        relevant = await store.search("Python FastAPI", scope="a")
        assert relevant[0].id == records[1].id
        assert set(item.id for item in relevant) == {r.id for r in records[:3]}
        assert all(item.scope == "a" for item in relevant)
        assert [item.id for item in await store.search("", scope="a")][:1] == [
            records[0].id
        ]


@pytest.mark.asyncio
async def test_unicode_retrieval_empty_results_and_escaped_wildcards(tmp_path):
    stores = [InMemoryMemoryStore(), SQLiteMemoryStore(tmp_path / "m.db")]
    for store in stores:
        await store.save(Memory(scope="c", content="项目采用中文说明文"))
        await store.save(Memory(scope="c", content="SQL contains foo_bar"))
        assert (await store.search("中文说明", scope="c"))[0].content == "项目采用中文说明文"
        assert (await store.search("foo_bar", scope="c"))[0].content == "SQL contains foo_bar"
        assert await store.search("nothingmatches", scope="c") == []
        assert await store.search("中文", scope="c", limit=0) == []


def test_memory_ranker_interface_and_tokenization():
    assert query_terms("What Python version?") == ("python", "version")
    assert query_terms("中文说明") == ("中文", "文说", "说明")
    memory = Memory(scope="s", content="Python version 3.12")
    assert LexicalMemoryRanker().score("python version", memory) > 0
    assert LexicalMemoryRanker().score("unrelated", memory) == 0


@pytest.mark.asyncio
async def test_custom_ranker_is_supported(tmp_path):
    class ConstantRanker:
        def score(self, query: str, memory: Memory) -> float:
            return float(len(memory.content))

    stores = [
        InMemoryMemoryStore(ranker=ConstantRanker()),
        SQLiteMemoryStore(tmp_path / "db", ranker=ConstantRanker()),
    ]
    for store in stores:
        await store.save(Memory(scope="s", content="Python"))
        await store.save(Memory(scope="s", content="Python version 3.12"))
        assert (await store.search("Python", scope="s"))[0].content == "Python version 3.12"
