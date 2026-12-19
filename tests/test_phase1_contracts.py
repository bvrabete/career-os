"""Phase 1 red-first contract tests for typed state, priority flags, and identity-keyed compression."""

from generation.claim_validation import validate_compression_manifest
from generation.state import (
    CVPipelineState,
    EvidenceItem,
    SelectionManifest,
    SynthesizedBullet,
    TailoredLongDraft,
)
from schemas.cv_models import CompressionDecision, CVRoleEntry, StructuredCVDocument


def test_compression_manifest_disambiguates_identical_bullets_by_evidence_ids() -> None:
    """Identical bullet text in distinct roles must pass when evidence_ids disambiguate each claim."""
    roles = [
        CVRoleEntry(
            title="Engineer",
            organization="First",
            bullets=["Improved reliability."],
            bullet_evidence_ids=[["ev_a"]],
        ),
        CVRoleEntry(
            title="Engineer",
            organization="Second",
            bullets=["Improved reliability."],
            bullet_evidence_ids=[["ev_b"]],
        ),
    ]
    before = StructuredCVDocument(experience_roles=roles)
    after = StructuredCVDocument(
        experience_roles=roles,
        compression_manifest=[
            CompressionDecision(
                action="retained",
                original_claims=["Improved reliability."],
                resulting_claim="Improved reliability.",
                evidence_ids=["ev_a"],
                reason="Core reliability achievement at First.",
            ),
            CompressionDecision(
                action="retained",
                original_claims=["Improved reliability."],
                resulting_claim="Improved reliability.",
                evidence_ids=["ev_b"],
                reason="Core reliability achievement at Second.",
            ),
        ],
    )
    validate_compression_manifest(before, after)


def test_evidence_and_long_draft_models_carry_priority_and_non_role_fields() -> None:
    """Typed evidence, long-draft, manifest, and pipeline state contracts carry priority and non-role fields."""
    item = EvidenceItem(
        id="ev_1",
        source_ref="wiki/experiences/role-a#achievement-1",
        source_type="experience",
        role_or_project="Staff Engineer",
        text="Reduced latency by 40%.",
        is_sole_requirement_support=True,
        priority_score=0.92,
    )
    assert item.is_sole_requirement_support is True
    assert item.priority_score == 0.92

    bullet = SynthesizedBullet(
        text=item.text,
        evidence_ids=[item.id],
        is_sole_requirement_support=True,
        priority_score=0.92,
    )
    assert bullet.is_sole_requirement_support is True
    assert bullet.priority_score == 0.92

    non_role = EvidenceItem(
        id="ev_proj_1",
        source_ref="wiki/projects/oss-tool#summary",
        source_type="project",
        role_or_project="OSS Tool",
        text="Maintained open-source CLI.",
    )
    long_draft = TailoredLongDraft(selected_non_role_entities=[non_role.model_dump()])
    assert len(long_draft.selected_non_role_entities) == 1

    manifest = SelectionManifest(sole_support_evidence_ids=["ev_1"])
    assert manifest.sole_support_evidence_ids == ["ev_1"]
    assert "budget_overflow_warning" in CVPipelineState.__annotations__
