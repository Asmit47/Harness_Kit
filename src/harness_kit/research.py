"""Read-only investigation with claim-level citations."""

from __future__ import annotations

import asyncio
import re
from collections.abc import Awaitable, Callable, Sequence
from hashlib import sha256
from typing import Any, TypedDict
from urllib.parse import urlsplit, urlunsplit

from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from pydantic import Field, ValidationError

from .runtime import Execution, Halt, Limits, Result, Schema, as_model, graph_config, run_sync


_INLINE_CITATION = re.compile(r"\[\s*S[0-9]+\b", re.IGNORECASE)


class SearchHit(Schema):
    url: str = Field(max_length=2048)
    title: str = Field(max_length=500)
    text: str = Field(min_length=1)


Search = Callable[[str], Sequence[SearchHit] | Awaitable[Sequence[SearchHit]]]


class ResearchConfig(Schema):
    limits: Limits = Limits(model_calls=12, tool_calls=8, seconds=120)
    rounds: int = Field(default=3, ge=1, le=20)
    concurrency: int = Field(default=3, ge=1, le=16)
    max_sources: int = Field(default=12, ge=1, le=100)
    excerpt_chars: int = Field(default=1000, ge=100, le=6000)
    repair: bool = True


class Source(SearchHit):
    id: str


class Evidence(Schema):
    source_id: str
    quote: str = Field(min_length=1, max_length=2000)


class Claim(Schema):
    text: str = Field(min_length=1, max_length=1000)
    evidence: list[Evidence] = Field(min_length=1, max_length=8)


class Conflict(Schema):
    description: str = Field(min_length=1, max_length=1000)
    evidence: list[Evidence] = Field(min_length=2, max_length=8)


class ResearchResult(Result):
    answer: str = ""
    sources: list[Source] = Field(default_factory=list)
    claims: list[Claim] = Field(default_factory=list)
    conflicts: list[Conflict] = Field(default_factory=list)
    gaps: list[str] = Field(default_factory=list)


class Queries(Schema):
    queries: list[str] = Field(max_length=8)


class Assessment(Schema):
    claims: list[Claim] = Field(max_length=12)
    conflicts: list[Conflict] = Field(max_length=6)
    gaps: list[str] = Field(max_length=8)
    follow_up: list[str] = Field(default_factory=list, max_length=8)


class Verdict(Schema):
    supported: list[int] = Field(max_length=12)
    confirmed_conflicts: list[int] = Field(max_length=6)


class ResearchState(TypedDict, total=False):
    question: str
    queries: list[str]
    seen: list[str]
    sources: list[Source]
    rounds: int
    draft: Assessment
    claims: list[Claim]
    conflicts: list[Conflict]
    repaired: bool
    dropped: bool
    repair_failed: bool


def _canonical(url: str) -> str | None:
    try:
        parsed = urlsplit(url)
        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.hostname
            or parsed.username
            or parsed.password
            or any(c.isspace() for c in url)
        ):
            return None
        return urlunsplit(
            (parsed.scheme, parsed.netloc.lower(), parsed.path or "/", parsed.query, "")
        )
    except ValueError:
        return None


class ResearchHarness:
    def __init__(self, model: Any, search: Search, config: ResearchConfig | None = None):
        self.model = as_model(model)
        self.search = search
        self.config = config or ResearchConfig()
        graph = StateGraph(ResearchState, context_schema=Execution)
        graph.add_node("plan", self._plan)
        graph.add_node("search", self._search)
        graph.add_node("assess", self._assess)
        graph.add_node("verify", self._verify)
        graph.add_node("repair", self._repair)
        graph.add_edge(START, "plan")
        graph.add_edge("plan", "search")
        graph.add_edge("search", "assess")
        graph.add_conditional_edges("assess", self._after_assess, {True: "search", False: "verify"})
        graph.add_conditional_edges("verify", self._can_repair, {True: "repair", False: END})
        graph.add_edge("repair", "verify")
        self._graph = graph.compile()

    async def _plan(self, state: ResearchState, runtime: Runtime[Execution]) -> dict:
        question = state["question"]
        try:
            plan = await runtime.context.ask(
                self.model,
                "research.plan",
                Queries,
                "Return focused search queries to answer the question.",
                {"question": question},
            )
            return {"queries": plan.queries or [question]}
        except Halt:
            return {"queries": [question]}

    async def _search(self, state: ResearchState, runtime: Runtime[Execution]) -> dict:
        execution = runtime.context
        already = set(state.get("seen", []))
        queries = []
        for raw in state["queries"]:
            query = " ".join(raw.split())[:500]
            if query and query.casefold() not in already:
                already.add(query.casefold())
                queries.append(query)
        remaining = self.config.limits.tool_calls - execution.metrics.tool_calls
        if queries and remaining <= 0:
            execution.exhausted = True
        queries = queries[:remaining]
        semaphore = asyncio.Semaphore(self.config.concurrency)

        async def search(query: str) -> Sequence[SearchHit]:
            async with semaphore:
                try:
                    hits = await execution.attempt("research.search", "tool", self.search, query)
                    if not isinstance(hits, Sequence) or isinstance(hits, (str, bytes)):
                        execution.issue("research.search", "invalid_hits")
                        return []
                    return hits[: self.config.max_sources * 2]
                except Halt:
                    return []

        sources = list(state.get("sources", []))
        urls = {item.url for item in sources}
        hashes = {sha256(" ".join(item.text.lower().split()).encode()).digest() for item in sources}
        responses = await asyncio.gather(*(search(query) for query in queries))
        for hits in responses:
            for item in hits:
                if len(sources) >= self.config.max_sources:
                    break
                try:
                    hit = SearchHit.model_validate(item)
                except ValidationError:
                    execution.issue("research.search", "invalid_hit")
                    continue
                url = _canonical(hit.url)
                excerpt = hit.text[: self.config.excerpt_chars].strip()
                digest = sha256(" ".join(excerpt.lower().split()).encode()).digest()
                if not url or not excerpt or url in urls or digest in hashes:
                    continue
                urls.add(url)
                hashes.add(digest)
                sources.append(
                    Source(id=f"S{len(sources) + 1}", url=url, title=hit.title, text=excerpt)
                )
        return {
            "sources": sources,
            "rounds": state.get("rounds", 0) + 1,
            "seen": sorted(already),
            "queries": [],
        }

    def _input(self, state: ResearchState) -> dict[str, Any]:
        return dict(
            question=state["question"],
            sources=[item.model_dump() for item in state.get("sources", [])],
        )

    async def _assessment(
        self,
        state: ResearchState,
        execution: Execution,
        stage: str,
        instructions: str,
        **extra: Any,
    ) -> Assessment:
        return await execution.ask(
            self.model,
            stage,
            Assessment,
            instructions
            + " Report only relevant claims grounded in the sources. Copy exact excerpts and "
            "source IDs for every claim. Describe unresolved conflicts with excerpts from "
            "different sources, identify coverage gaps and propose targeted follow-up queries. "
            "Do not put citation markers in claim or conflict prose. Use the evidence fields.",
            {**self._input(state), **extra},
        )

    async def _assess(self, state: ResearchState, runtime: Runtime[Execution]) -> dict:
        if not state["sources"]:
            return {}
        try:
            draft = await self._assessment(
                state, runtime.context, "research.assess", "Evaluate coverage and draft the answer."
            )
            return {"draft": draft, "queries": draft.follow_up if draft.gaps else []}
        except Halt:
            return {}

    def _after_assess(self, state: ResearchState) -> bool:
        return bool(
            state["rounds"] < self.config.rounds
            and any(
                " ".join(query.split())[:500].casefold() not in state["seen"]
                for query in state["queries"]
            )
        )

    async def _verify(self, state: ResearchState, runtime: Runtime[Execution]) -> dict:
        if state.get("repair_failed"):
            return {}
        draft = state.get("draft")
        if not draft:
            return {"claims": [], "conflicts": []}
        sources = {source.id: source.text for source in state["sources"]}

        def grounded(evidence: list[Evidence]) -> bool:
            return all(
                ref.quote.strip() and ref.quote in sources.get(ref.source_id, "")
                for ref in evidence
            )

        claims = [
            claim
            for claim in draft.claims
            if grounded(claim.evidence) and not _INLINE_CITATION.search(claim.text)
        ]
        conflicts = [
            item
            for item in draft.conflicts
            if grounded(item.evidence) and len({ref.source_id for ref in item.evidence}) > 1
        ]
        if claims or conflicts:
            try:
                verdict = await runtime.context.ask(
                    self.model,
                    "research.verify",
                    Verdict,
                    "Independently verify that each entry is relevant to the question and "
                    "fully entailed by its quoted evidence. For conflicts require actual "
                    "disagreement. Return only supported zero-based indices.",
                    {
                        "question": state["question"],
                        "claims": [c.model_dump() for c in claims],
                        "conflicts": [c.model_dump() for c in conflicts],
                    },
                )
                claims = [claim for i, claim in enumerate(claims) if i in verdict.supported]
                conflicts = [
                    item for i, item in enumerate(conflicts) if i in verdict.confirmed_conflicts
                ]
            except Halt:
                claims, conflicts = [], []
        dropped = len(claims) != len(draft.claims) or len(conflicts) != len(draft.conflicts)
        if dropped:
            runtime.context.issue("research.verify", "unsupported_evidence")
        return {"claims": claims, "conflicts": conflicts, "dropped": dropped}

    def _can_repair(self, state: ResearchState) -> bool:
        return self.config.repair and state.get("dropped", False) and not state.get("repaired")

    async def _repair(self, state: ResearchState, runtime: Runtime[Execution]) -> dict:
        try:
            draft = await self._assessment(
                state,
                runtime.context,
                "research.repair",
                "Repair citation and support errors. Keep only claims supported by supplied quotes.",
                previous=state["draft"].model_dump(),
            )
            return {"draft": draft, "repaired": True}
        except Halt:
            # Reuse the verified subset and avoid another verification call.
            return {"repaired": True, "repair_failed": True}

    async def arun(self, question: str) -> ResearchResult:
        if not question.strip():
            raise ValueError("question must be nonempty")
        execution = Execution(self.config.limits)
        state = await self._graph.ainvoke(
            ResearchState(question=question), config=graph_config(), context=execution
        )
        claims, conflicts = state.get("claims", []), state.get("conflicts", [])
        draft = state.get("draft")
        gaps = list(draft.gaps if draft else [])
        if state.get("dropped"):
            gaps.append("Some proposed findings could not be verified.")
        if not claims:
            gaps.append("Insufficient verified evidence to answer the question.")
        cited = {ref.source_id for entry in [*claims, *conflicts] for ref in entry.evidence}

        def render(text: str, evidence: list[Evidence]) -> str:
            references = ", ".join(dict.fromkeys(ref.source_id for ref in evidence))
            return f"{text} [{references}]"

        lines = [render(item.text, item.evidence) for item in claims]
        lines.extend(render(item.description, item.evidence) for item in conflicts)
        if not claims:
            lines.insert(0, "Insufficient verified evidence to answer.")
        if conflicts:
            execution.warnings.append("The sources disagree on one or more findings.")
        return ResearchResult(
            **execution.fields("partial" if gaps or conflicts else "completed"),
            answer="\n\n".join(lines),
            claims=claims,
            conflicts=conflicts,
            gaps=gaps,
            sources=[source for source in state["sources"] if source.id in cited],
        )

    def run(self, question: str) -> ResearchResult:
        return run_sync(lambda: self.arun(question))
