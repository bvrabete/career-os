"""Tests for node feedback logging in generate_cv."""

from unittest.mock import patch

from generate_cv import _print_node_feedback


class TestGenerateCVFeedback:
    """Test suite for _print_node_feedback in generate_cv."""

    def test_stage1_node_feedback(self) -> None:
        with patch("generate_cv.logger.info") as mock_info:
            _print_node_feedback(
                "job_analyzer",
                {"target_role": "Staff Engineer", "archive_organization_slug": "acme-corp"},
            )
            mock_info.assert_called_once()
            assert "Staff Engineer" in mock_info.call_args[0]
            assert "acme-corp" in mock_info.call_args[0]

        with patch("generate_cv.logger.info") as mock_info:
            _print_node_feedback(
                "requirement_extractor",
                {
                    "requirements": [{"eligible_for_selection": True}, {"eligible_for_selection": False}],
                    "excluded_unverified_requirements": [{"id": "req-2"}],
                    "eligibility_constraints": [{"id": "elig-1"}],
                },
            )
            mock_info.assert_called_once()
            assert 1 in mock_info.call_args[0]
            assert 2 in mock_info.call_args[0]

        with patch("generate_cv.logger.info") as mock_info:
            _print_node_feedback(
                "strategy_selector",
                {
                    "strategy_decision": {
                        "target_region": "netherlands",
                        "location_status": "resolved",
                        "target_track": "staff-principal",
                        "track_status": "resolved",
                    }
                },
            )
            mock_info.assert_called_once()
            assert "netherlands" in mock_info.call_args[0]
            assert "staff-principal" in mock_info.call_args[0]

    def test_retriever_feedback_with_selected_entries(self) -> None:
        state = {
            "selected_entries": ["exp1", "exp2", "exp3"],
            "skills_entries": ["skill1", "skill2"],
        }
        with patch("generate_cv.logger.info") as mock_info:
            _print_node_feedback("retriever", state)
            mock_info.assert_called_once()
            args = mock_info.call_args[0]
            assert 3 in args
            assert 2 in args

    def test_retriever_feedback_with_fallback_key(self) -> None:
        state = {
            "retrieved_experiences": ["exp1", "exp2"],
            "skills_entries": ["skill1"],
        }
        with patch("generate_cv.logger.info") as mock_info:
            _print_node_feedback("retriever", state)
            mock_info.assert_called_once()
            args = mock_info.call_args[0]
            assert 2 in args
            assert 1 in args

    def test_retriever_feedback_empty_state(self) -> None:
        state: dict[str, list[str]] = {}
        with patch("generate_cv.logger.info") as mock_info:
            _print_node_feedback("retriever", state)
            mock_info.assert_called_once()
            args = mock_info.call_args[0]
            assert 0 in args

    def test_drafter_feedback(self) -> None:
        state = {"draft_cv": "Hello world CV content"}
        with patch("generate_cv.logger.info") as mock_info:
            _print_node_feedback("drafter", state)
            mock_info.assert_called_once()
            args = mock_info.call_args[0]
            assert len("Hello world CV content") in args

    def test_refiner_feedback(self) -> None:
        state_ok = {"refiner_feedback": ""}
        with patch("generate_cv.logger.info") as mock_info:
            _print_node_feedback("refiner", state_ok)
            mock_info.assert_called_once_with("  📐 [Refiner Guard] %s", "Page budget OK")

        state_exceeded = {"refiner_feedback": "Exceeded by 50 lines"}
        with patch("generate_cv.logger.info") as mock_info:
            _print_node_feedback("refiner", state_exceeded)
            mock_info.assert_called_once_with(
                "  📐 [Refiner Guard] %s", "Page budget exceeded -> routing to compressor"
            )

    def test_compressor_feedback(self) -> None:
        state = {"compression_count": 2}
        with patch("generate_cv.logger.info") as mock_info:
            _print_node_feedback("compressor", state)
            mock_info.assert_called_once()
            args = mock_info.call_args[0]
            assert 2 in args

    def test_auditor_feedback_pass(self) -> None:
        state = {
            "ats_scorecard": {"total_score": 92},
            "audit_feedback": "PASS - Great fit",
            "hr_review_status": "pass",
            "iteration_count": 1,
        }
        with patch("generate_cv.logger.info") as mock_info:
            _print_node_feedback("auditor", state)
            mock_info.assert_called_once()
            args = mock_info.call_args[0]
            assert 92 in args
            assert "pass" in args

    def test_auditor_feedback_rewrite(self) -> None:
        state = {
            "ats_scorecard": {"total_score": 65},
            "audit_feedback": "REWRITE - Missing keywords",
            "hr_review_status": "review_required",
            "iteration_count": 1,
        }
        with patch("generate_cv.logger.info") as mock_info, patch("generate_cv.logger.warning") as mock_warning:
            _print_node_feedback("auditor", state)
            mock_info.assert_called_once()
            mock_warning.assert_not_called()
