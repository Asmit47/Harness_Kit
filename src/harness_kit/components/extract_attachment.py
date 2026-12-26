"""Attach checked fields at the boundary where the host will consume them."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel

from .._extraction import Document, ExtractionConfig
from ..runtime import Limits
from ._attachment import Check, Reply, attach_checks
from .extract import aextract_and_check


def extract_check(
    *,
    model: Any,
    schema: type[BaseModel],
    document: str = "document",
    result: str = "extracted",
    config: ExtractionConfig | None = None,
    limits: Limits | None = None,
) -> Check:
    """Configure extraction that writes only source-checked fields."""
    if not document.strip() or not result.strip() or document == result:
        raise ValueError("Document and result fields must be nonblank and distinct")
    if not isinstance(schema, type) or not issubclass(schema, BaseModel):
        raise TypeError("schema must be a Pydantic model class")

    async def apply(reply: Reply) -> None:
        text = reply.read(document)
        if isinstance(text, dict):
            text = Document.model_validate(text)
        if text is None or (isinstance(text, str) and not text.strip()):
            reply.write_field(result, {})
            return
        checked = await aextract_and_check(
            text=text, schema=schema, model=model, config=config, limits=limits
        )
        reply.write_field(
            result,
            {
                name: value
                for name, value in checked.partial_data.items()
                if checked.evidence.get(name)
            },
        )

    return Check("extract", apply, input_field=document, output_field=result)


def attach_extraction(
    target: Any,
    *,
    model: Any,
    schema: type[BaseModel],
    document: str = "document",
    result: str = "extracted",
    config: ExtractionConfig | None = None,
    limits: Limits | None = None,
) -> Any:
    """Attach extraction to a Python function or LangGraph node returning a dictionary."""
    check = extract_check(
        model=model, schema=schema, document=document, result=result, config=config, limits=limits
    )
    return attach_checks(target, check)
