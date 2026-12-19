"""Fail-fast contracts for model and state boundaries."""

from typing import Any
from unittest.mock import MagicMock

import pytest
from pydantic import BaseModel

from generation.formatting import invoke_drafter_llm_with_fallback, invoke_structured_llm
from generation.selection_nodes import node_evidence_selector


class ResponseSchema(BaseModel):
    value: str


def test_structured_failure_does_not_invoke_unstructured_model() -> None:
    model = MagicMock()
    model.with_structured_output.return_value.invoke.side_effect = ValueError("bad output")
    with pytest.raises(RuntimeError, match="Structured LLM invocation failed") as exc:
        invoke_structured_llm(model, ResponseSchema, [])
    assert isinstance(exc.value.__cause__, ValueError)
    model.invoke.assert_not_called()


def test_drafter_failure_does_not_retry() -> None:
    model = MagicMock()
    model.invoke.side_effect = RuntimeError("rate limit")
    with pytest.raises(RuntimeError, match="Drafting model invocation failed") as exc:
        invoke_drafter_llm_with_fallback(model, "system", "prompt")
    assert str(exc.value.__cause__) == "rate limit"
    assert model.invoke.call_count == 1


def test_selector_rejects_missing_inputs() -> None:
    state: Any = {}
    with pytest.raises(ValueError, match="requires requirements and candidate evidence"):
        node_evidence_selector(state)
