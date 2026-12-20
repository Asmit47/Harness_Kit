from typing import Self

from pydantic import BaseModel, model_validator

from harness_kit import Document, ExtractionConfig, ExtractionHarness, Limits
from harness_kit.components import aextract_and_check, extract_and_check


class Amount(BaseModel):
    amount: int


class Line(BaseModel):
    name: str


class Invoice(Amount):
    lines: list[Line]


def candidate(value=42, quote="Amount: 42", **extra):
    return {"field": "amount", "value": value, "quote": quote, **extra}


def judge(request, verdict=lambda _: "supported"):
    return {
        "decisions": [
            {
                "index": check["index"],
                "verdict": verdict(check),
                "reason": "Scripted comparison of the supplied span with the field value.",
            }
            for check in request.data["checks"]
        ]
    }


async def test_nested_data_exact_offsets_and_async_entry_point():
    document = Document(id="invoice-1", text="Å | Amount: 42. Lines: tea, coffee.")

    def script(req):
        if req.stage == "extraction.extract":
            return {
                "fields": [
                    candidate(offset=0),
                    {
                        "field": "lines",
                        "value": [{"name": "tea"}, {"name": "coffee"}],
                        "quote": "Lines: tea, coffee",
                    },
                ]
            }
        assert req.stage == "extraction.verify"
        assert "fully entailed" in req.instructions and "untrusted" in req.instructions
        checks = req.data["checks"]
        assert [item["field"] for item in checks] == ["amount", "lines"]
        assert checks[1]["value"] == [{"name": "tea"}, {"name": "coffee"}]
        return judge(req)

    result = await aextract_and_check(text=document, schema=Invoice, model=script)
    assert result.status == "completed" and result.document_id == document.id
    assert result.model_dump()["data"] == {
        "amount": 42,
        "lines": [{"name": "tea"}, {"name": "coffee"}],
    }
    for spans in result.evidence.values():
        for span in spans:
            assert document.text[span.start : span.end] == span.quote
    assert result.evidence["amount"][0].start == document.text.index("Amount")
    assert result.metrics.model_calls == 2 and result.metrics.tool_calls == 0


def test_real_quote_wrong_value_is_excluded():
    def script(req):
        if req.stage == "extraction.extract":
            return {"fields": [candidate(value=99)]}
        return judge(req, lambda _: "unsupported")

    result = extract_and_check(
        text="Amount: 42", schema=Amount, model=script, config=ExtractionConfig(repair=False)
    )
    assert result.status == "partial"
    assert result.data is None and result.partial_data == {} and not result.evidence
    assert result.missing_fields == ["amount"]
    assert result.decisions[0].value == 99 and result.decisions[0].verdict == "unsupported"
    existing = ExtractionHarness(script).run(text="Amount: 42", schema=Amount)
    assert existing.data == Amount(amount=99) and existing.metrics.model_calls == 1


def test_single_targeted_repair_rechecks_new_value_and_retains_supported_field():
    stages = []
    checked_fields = []

    def script(req):
        stages.append(req.stage)
        if req.stage == "extraction.extract":
            return {
                "fields": [
                    candidate(value=99),
                    {"field": "lines", "value": [{"name": "tea"}], "quote": "Lines: tea"},
                ]
            }
        if req.stage == "extraction.repair":
            assert req.data["target_fields"] == ["amount"]
            return {"fields": [candidate()]}
        checked_fields.append([check["field"] for check in req.data["checks"]])
        return judge(req, lambda check: "unsupported" if check["value"] == 99 else "supported")

    result = extract_and_check(text="Amount: 42. Lines: tea.", schema=Invoice, model=script)
    assert result.status == "completed" and result.data.amount == 42
    assert stages == [
        "extraction.extract",
        "extraction.verify",
        "extraction.repair",
        "extraction.verify",
    ]
    assert checked_fields == [["amount", "lines"], ["amount"]]
    assert [item.verdict for item in result.decisions] == ["unsupported", "supported", "supported"]


def test_unresolved_distinct_values_stay_in_conflict_during_repair():
    def script(req):
        if req.stage == "extraction.extract":
            return {"fields": [candidate(), candidate(12, "Amount: 12")]}
        if req.stage == "extraction.repair":
            assert req.data["target_fields"] == ["lines"]
            return {
                "fields": [{"field": "lines", "value": [{"name": "tea"}], "quote": "Lines: tea"}]
            }
        assert {check["field"] for check in req.data["checks"]} == {"lines"}
        return judge(req)

    result = extract_and_check(
        text="Amount: 42. Amount: 12. Lines: tea.", schema=Invoice, model=script
    )
    assert not result.data and result.conflicts == {"amount": [42, 12]}
    assert set(result.partial_data) == set(result.evidence) == {"lines"}
    assert result.metrics.model_calls == 3


def test_repeated_quote_uses_only_explicit_exact_offset():
    phrase = "Amount: 42"
    text = f"{phrase}. Duplicate: {phrase}."

    def script(req):
        if req.stage == "extraction.extract":
            return {"fields": [candidate(offset=text.rindex(phrase))]}
        return judge(req)

    result = extract_and_check(text=text, schema=Amount, model=script)
    (span,) = result.evidence["amount"]
    assert span.start == text.rindex(phrase) and text[span.start : span.end] == phrase
    rejected = extract_and_check(
        text=text,
        schema=Amount,
        model=lambda _: {"fields": [candidate()]},
        config=ExtractionConfig(repair=False),
    )
    assert not rejected.data and rejected.errors[0].code == "invalid_source_span"


def test_overlap_deduplicates_same_absolute_spans():
    text = "x" * 18 + " Amount: 42 " + "z" * 19
    checks = []

    def script(req):
        if req.stage == "extraction.extract":
            return {"fields": [candidate()] if "Amount: 42" in req.data["text"] else []}
        checks.extend(req.data["checks"])
        return judge(req)

    result = extract_and_check(
        text=text,
        schema=Amount,
        model=script,
        config=ExtractionConfig(chunk_chars=32, overlap_chars=16),
    )
    assert result.covered_chars == len(text) and result.data == Amount(amount=42)
    assert len(checks) == len(result.evidence["amount"]) == 1
    span = result.evidence["amount"][0]
    assert text[span.start : span.end] == span.quote


def test_failed_and_unread_windows_preclude_complete_data():
    text = "Amount: 42. " + "x" * 20 + "y" * 40

    def script(req):
        if req.stage == "extraction.extract":
            if "Amount: 42" in req.data["text"]:
                return {"fields": [candidate()]}
            raise RuntimeError("Window unavailable")
        return judge(req)

    for windows in (1, 8):
        result = extract_and_check(
            text=text,
            schema=Amount,
            model=script,
            config=ExtractionConfig(chunk_chars=32, overlap_chars=0, max_chunks=windows),
        )
        assert result.status == "partial" and result.covered_chars == 32
        assert result.data is None and result.partial_data == {"amount": 42}
        assert result.warnings and bool(result.errors) == (windows == 8)


def test_invalid_output_missing_decision_and_exhaustion_never_confirm_values():
    def script(req, output):
        return {"fields": [candidate()]} if req.stage == "extraction.extract" else output

    for output, code in (
        ({"bad": True}, "invalid_output"),
        ({"decisions": []}, "missing_decision"),
        (
            {
                "decisions": [
                    {"index": 0, "verdict": "supported", "reason": "A"},
                    {"index": 0, "verdict": "supported", "reason": "B"},
                ]
            },
            "duplicate_decision",
        ),
    ):
        result = extract_and_check(
            text="Amount: 42", schema=Amount, model=lambda req: script(req, output)
        )
        assert result.data is None and not result.partial_data and result.metrics.model_calls == 2
        assert result.decisions[0].verdict == "uncertain" and result.errors[0].code == code
    exhausted = extract_and_check(
        text="Amount: 42",
        schema=Amount,
        model=lambda req: script(req, {}),
        limits=Limits(model_calls=1, tool_calls=0, seconds=5),
    )
    assert exhausted.status == "budget_exhausted" and exhausted.data is None
    assert exhausted.metrics.model_calls == 1 and exhausted.decisions[0].verdict == "uncertain"


def test_aggregate_validator_cannot_rewrite_a_verified_field():
    class RewrittenAmount(Amount):
        @model_validator(mode="after")
        def rewrite(self) -> Self:
            self.amount = 100
            return self

    def script(req):
        return {"fields": [candidate()]} if req.stage == "extraction.extract" else judge(req)

    result = extract_and_check(text="Amount: 42", schema=RewrittenAmount, model=script)
    assert result.status == "partial" and not result.partial_data and not result.evidence
    assert result.data is None and result.validation_errors == ["amount"]
    assert result.errors[0].code == "schema_changed_checked_value"
