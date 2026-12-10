"""Deterministic, dependency-free lexical memory relevance ranking."""

from __future__ import annotations

import re
from typing import Protocol

from elynt.core.models import Memory

_WORDS = re.compile(r"[a-z0-9_]+|[\u3400-\u9fff]+")
# Bound lexical query parsing and SQLite LIKE parameters for untrusted queries.
_MAX_QUERY_CHARS = 4096
_MAX_QUERY_TERMS = 64
_STOPWORDS = frozenset(
    {"a", "an", "and", "are", "can", "do", "does", "for", "how", "i", "in",
     "is", "it", "me", "my", "of", "on", "or", "the", "to", "what", "which",
     "who", "why", "with", "you"}
)


def query_terms(query: str) -> tuple[str, ...]:
    """Tokenize a bounded prefix into up to 64 distinct Latin/CJK terms."""
    distinct: dict[str, None] = {}
    for word in _WORDS.findall(query[:_MAX_QUERY_CHARS].casefold()):
        if word in _STOPWORDS:
            continue
        if "\u3400" <= word[0] <= "\u9fff" and len(word) > 1:
            tokens = (word[i : i + 2] for i in range(len(word) - 1))
        elif len(word) >= 2 or "\u3400" <= word[0] <= "\u9fff":
            tokens = (word,)
        else:
            continue
        for token in tokens:
            distinct[token] = None
            if len(distinct) >= _MAX_QUERY_TERMS:
                return tuple(distinct)
    return tuple(distinct)


class MemoryRanker(Protocol):
    def score(self, query: str, memory: Memory) -> float: ...


class LexicalMemoryRanker:
    """Favor coverage of distinct query terms over insertion recency."""

    def score(self, query: str, memory: Memory) -> float:
        terms = query_terms(query)
        if not terms:
            return 0.0
        text = memory.content.casefold()
        matches = sum(term in text for term in terms)
        if not matches:
            return 0.0
        score = (matches / len(terms)) * 10 + matches
        # Do not scan unbounded user input for the exact-match bonus.
        if len(query) <= _MAX_QUERY_CHARS and query.strip().casefold() in text:
            score += 5
        return float(score)


def rank_memories(
    query: str,
    candidates: list[Memory],
    limit: int,
    ranker: MemoryRanker,
) -> list[Memory]:
    if limit <= 0:
        return []
    if not query_terms(query):
        return sorted(candidates, key=lambda m: (m.created_at, m.id), reverse=True)[:limit]
    scored = [(ranker.score(query, item), item) for item in candidates]
    scored = [(score, item) for score, item in scored if score > 0]
    scored.sort(
        key=lambda entry: (entry[0], entry[1].created_at, entry[1].id),
        reverse=True,
    )
    return [item for _, item in scored[:limit]]
