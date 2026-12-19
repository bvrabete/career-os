"""Red-first tests for preserving last-bullet role timelines in compression and auditor evidence context."""

from typing import Any

from langchain_core.messages import AIMessage

from generation.node_helpers import apply_compression_plan
import generation.nodes as nodes_module
from generation.nodes import node_auditor
from schemas.cv_models import CompressionPlanOutput, CVRoleEntry, OmittedClaim, StructuredCVDocument


def test_apply_compression_plan_preserves_last_bullet_to_avoid_timeline_gap() -> None:
    """Compression must never omit a role's sole remaining bullet and erase its tenure from the timeline."""
    before_doc = StructuredCVDocument(
        experience_roles=[
            CVRoleEntry(
                title="Co-Founder and CTO",
                organization="ShareMy",
                dates_display="Jul 2017 - Jan 2019",
                bullets=["Led company to Techstars finalist."],
                bullet_evidence_ids=[["ev_sharemy"]],
            )
        ]
    )
    plan = CompressionPlanOutput(
        omissions=[OmittedClaim(evidence_id="ev_sharemy", reason="Lower relevance.")],
    )
    after_doc = apply_compression_plan(before_doc, plan)
    assert len(after_doc.experience_roles) == 1
    assert after_doc.experience_roles[0].bullets == ["Led company to Techstars finalist."]
    assert after_doc.compression_manifest[0].action == "retained"


def test_node_auditor_passes_verified_selection_manifest_evidence(monkeypatch) -> None:
    """node_auditor must include verified selection_manifest evidence so the auditor can check metrics."""
    seen_prompts: list[str] = []

    class _FakeAuditLLM:
        def invoke(self, messages: list[Any]) -> AIMessage:
            seen_prompts.append(str(messages[-1].content))
            return AIMessage(content='{"pass": true, "ats_score": {"total_score": 90}, "rewrite_checklist": []}')

    monkeypatch.setattr(nodes_module, "get_model_for_step", lambda *_, **__: _FakeAuditLLM())
    node_auditor({
        "job_description": "Tech Lead",
        "draft_cv": "# Candidate\n- Delivered 29,452+ deployments.",
        "skills_entries": ["Kubernetes"],
        "selection_manifest": {
            "selected_evidence": [
                {
                    "id": "ev_vm_1",
                    "role_or_project": "Virgin Media",
                    "text": "Delivered 29,452+ deployments across 93 repositories.",
                }
            ]
        },
    })
    assert len(seen_prompts) == 1
    assert "29,452+ deployments across 93 repositories." in seen_prompts[0]
