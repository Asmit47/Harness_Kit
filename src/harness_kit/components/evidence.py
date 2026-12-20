"""Check factual claims against source text supplied by the caller."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Annotated, Any, Literal

from pydantic import ConfigDict, Field, StringConstraints

from ..runtime import Execution, Halt, Limits, Model, Output, Result, Schema, as_model, run_sync

_DEFAULT_LIMITS = Limits(model_calls=4, tool_calls=0, seconds=60)
_Nonblank = Annotated[str, StringConstraints(pattern=r"\S")]
_Verdict = Literal["supported", "unsupported", "uncertain"]


class EvidenceSource(Schema):
    """Source text indexed by a caller-assigned ID."""

    model_config = ConfigDict(extra="ignore", from_attributes=True)

    id: _Nonblank
    text: _Nonblank


class EvidenceReference(Schema):
    source_id: str
    quote: str = Field(min_length=1, max_length=2000)


class EvidenceClaim(Schema):
    id: _Nonblank
    text: _Nonblank
    evidence: list[EvidenceReference] = Field(default_factory=list)


class ClaimVerdict(Schema):
    claim_id: _Nonblank
    text: _Nonblank
    verdict: _Verdict
    reason: _Nonblank
    evidence: list[EvidenceReference] = Field(default_factory=list)


class EvidenceResult(Result):
    verdicts: list[ClaimVerdict] = Field(default_factory=list)


class _DraftClaims(Schema):
    claims: list[_Nonblank]


class _Judgment(Schema):
    claim_id: _Nonblank
    verdict: _Verdict
    reason: _Nonblank
    evidence: list[EvidenceReference]


class _Judgments(Schema):
    verdicts: list[_Judgment]


def _grounded(
    evidence: Sequence[EvidenceReference], sources: Mapping[str, str], *, min_sources: int = 1
) -> bool:
    return len({ref.source_id for ref in evidence}) >= min_sources and all(
        ref.quote.strip() and ref.quote in sources.get(ref.source_id, "") for ref in evidence
    )


async def _judge_evidence(
    execution: Execution,
    model: Model,
    stage: str,
    schema: type[Output],
    *,
    focus: str,
    directions: str,
    data: dict[str, Any],
) -> Output:
    return await execution.ask(
        model,
        stage,
        schema,
        focus + "fully entailed by its quoted evidence. " + directions,
        data,
    )


def _unique(ids: Sequence[str], name: str) -> None:
    if len(set(ids)) != len(ids):
        raise ValueError(f"{name} IDs must be unique")


def _verdict(
    claim: EvidenceClaim,
    verdict: _Verdict,
    reason: str,
    evidence: Sequence[EvidenceReference] = (),
) -> ClaimVerdict:
    return ClaimVerdict(
        claim_id=claim.id, text=claim.text, verdict=verdict, reason=reason, evidence=list(evidence)
    )


async def acheck_evidence(
    *,
    sources: Sequence[EvidenceSource | Mapping[str, Any]],
    model: Any,
    draft: str | None = None,
    claims: Sequence[EvidenceClaim | Mapping[str, Any]] | None = None,
    limits: Limits | None = None,
) -> EvidenceResult:
    """Check exactly one draft or ordered set of claims. Only the supplied model is called."""
    if (draft is None) == (claims is None):
        raise ValueError("Supply exactly one of draft or claims")
    if draft is not None and not draft.strip():
        raise ValueError("draft must be nonblank")
    source_text = {}
    for record in sources:
        source = EvidenceSource.model_validate(record)
        if source.id in source_text:
            raise ValueError("Source IDs must be unique")
        source_text[source.id] = source.text
    identified = [EvidenceClaim.model_validate(claim) for claim in claims or ()]
    _unique([claim.id for claim in identified], "Claim")
    judge = as_model(model)
    execution = Execution(limits or _DEFAULT_LIMITS)
    if draft is not None:
        try:
            extracted = await execution.ask(
                judge,
                "evidence.identify",
                _DraftClaims,
                "Identify all checkable factual claims in the draft, including uncited claims. "
                "Copy each claim as a verbatim excerpt in draft order. Keep qualifications and "
                "negations. Omit opinions, questions and instructions. Return an empty list "
                "only if the draft contains no factual claims.",
                {"draft": draft},
            )
        except Halt:
            return EvidenceResult(**execution.fields("failed"))
        if any(claim not in draft for claim in extracted.claims):
            execution.issue("evidence.identify", "invalid_claim_excerpt")
            return EvidenceResult(**execution.fields("failed"))
        identified = [
            EvidenceClaim(id=f"C{i}", text=claim)
            for i, claim in enumerate(sorted(extracted.claims, key=draft.index), 1)
        ]
    if not identified:
        return EvidenceResult(**execution.fields("completed"))
    if not source_text:
        return EvidenceResult(
            **execution.fields("completed"),
            verdicts=[
                _verdict(claim, "unsupported", "No sources were supplied.") for claim in identified
            ],
        )

    stage = "evidence.verify"
    try:
        checked = await _judge_evidence(
            execution,
            judge,
            stage,
            _Judgments,
            focus="Independently verify that each supported claim is ",
            directions=(
                "Look at all supplied source text, including context outside candidate quotes. "
                "Check qualifications, entities, dates and scope. A matching quote alone does "
                "not establish support. For every claim ID return a verdict and a concise reason. "
                "Select exact quotes and source IDs directly from the supplied sources, whether "
                "or not the claim came with references. Require evidence for supported claims. "
                "Use unsupported when there is no relevant evidence or it contradicts the claim. "
                "Use uncertain when material evidence conflicts or is ambiguous. For actual "
                "disagreement include exact excerpts from both sides."
            ),
            data={
                "claims": [claim.model_dump() for claim in identified],
                "sources": [{"id": key, "text": value} for key, value in source_text.items()],
            },
        )
    except Halt:
        return EvidenceResult(
            **execution.fields("failed"),
            verdicts=[
                _verdict(claim, "uncertain", "Verification could not finish.")
                for claim in identified
            ],
        )

    issues_before_validation = len(execution.errors)
    rows: dict[str, list[_Judgment]] = {claim.id: [] for claim in identified}
    for row in checked.verdicts:
        if row.claim_id not in rows:
            execution.issue(stage, "unknown_claim_id")
        else:
            rows[row.claim_id].append(row)
    verdicts = []
    for claim in identified:
        matches = rows[claim.id]
        if len(matches) != 1:
            execution.issue(stage, "duplicate_verdict" if matches else "missing_verdict")
            verdicts.append(_verdict(claim, "uncertain", "No unique model verdict was returned."))
            continue
        row = matches[0]
        if (row.evidence or row.verdict == "supported") and not _grounded(
            row.evidence, source_text
        ):
            execution.issue(stage, "invalid_reference")
            verdicts.append(
                _verdict(claim, "uncertain", "The returned evidence could not be verified.")
            )
            continue
        verdicts.append(_verdict(claim, row.verdict, row.reason, row.evidence))
    return EvidenceResult(
        **execution.fields(
            "partial" if len(execution.errors) > issues_before_validation else "completed"
        ),
        verdicts=verdicts,
    )


def check_evidence(
    *,
    sources: Sequence[EvidenceSource | Mapping[str, Any]],
    model: Any,
    draft: str | None = None,
    claims: Sequence[EvidenceClaim | Mapping[str, Any]] | None = None,
    limits: Limits | None = None,
) -> EvidenceResult:
    """Run the evidence checker synchronously. Use acheck_evidence in an event loop."""
    return run_sync(
        lambda: acheck_evidence(
            sources=sources, model=model, draft=draft, claims=claims, limits=limits
        )
    )


def evidence_node(
    model: Any,
    *,
    draft_key: str = "draft",
    sources_key: str = "sources",
    result_key: str = "evidence",
    limits: Limits | None = None,
) -> Callable[[Mapping[str, Any]], Awaitable[dict[str, EvidenceResult]]]:
    """Build an async LangGraph node that reads two keys and writes only the result key."""
    keys = (draft_key, sources_key, result_key)
    if any(not key.strip() for key in keys) or len(set(keys)) != len(keys):
        raise ValueError("State keys must be nonblank and distinct")
    judge = as_model(model)

    async def check(state: Mapping[str, Any]) -> dict[str, EvidenceResult]:
        result = await acheck_evidence(
            draft=state[draft_key], sources=state[sources_key], model=judge, limits=limits
        )
        return {result_key: result}

    return check
