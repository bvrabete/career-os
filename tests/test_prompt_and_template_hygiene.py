"""Layer 4: Static prompt, template, CSS, pytest-standard, and 500-line modularity gate tests."""

from pathlib import Path
import re

import yaml

from schemas.wiki_models import VALID_EMPLOYMENT_TYPES


FORBIDDEN_PERSONAL_STRINGS = [
    "Intel Corporation",
    "intel-corporation",
    "Virgin Media",
    "virgin-media",
    "Smart-RS",
    "smart-rs",
    "Allwayswithyou",
    "allwayswithyou",
    "Dell Corp",
    "BlackBox",
    "US 10,912,283",
    "Red Foundation",
    "llm-wiki-brad",
]


class TestPromptAndTemplateHygiene:
    """Static verification of zero personal data leakage, prompt placeholders, CSS rules, and file sizes."""

    repo_root: Path = Path(__file__).parent.parent

    def test_zero_personal_profile_leakage_in_prompts_templates_and_configs(self) -> None:
        """Verify zero personal employer/patent/path strings exist in prompts, templates, or config files."""
        scan_paths: list[Path] = []
        scan_paths.extend((self.repo_root / "src" / "prompts").rglob("*.txt"))
        scan_paths.extend((self.repo_root / "llm-wiki.template").rglob("*.md"))
        scan_paths.extend((self.repo_root / "llm-wiki.template").rglob("*.json"))
        scan_paths.extend(self.repo_root.glob("config.*.yaml"))
        scan_paths.append(self.repo_root / "src" / "tools" / "external_auditor.py")

        violations: list[str] = []
        for path in scan_paths:
            if not path.is_file():
                continue
            text = path.read_text(encoding="utf-8")
            for forbidden in FORBIDDEN_PERSONAL_STRINGS:
                if forbidden.lower() in text.lower():
                    rel = path.relative_to(self.repo_root)
                    violations.append(f"{rel} contains forbidden string '{forbidden}'")

        assert violations == [], "\n".join(violations)

    def test_prompt_placeholder_parity(self) -> None:
        """Verify critical prompt placeholders exist in externalized prompt templates."""
        cv_prompts = self.repo_root / "src" / "prompts" / "cv_gen"
        for comp_name in ["compress_experience.txt", "compress_to_one_liner.txt", "compress_grouped_experience.txt"]:
            text = (cv_prompts / comp_name).read_text(encoding="utf-8")
            assert "{CONTENT}" in text
            assert "{KEYWORDS}" in text

        auditor_text = (cv_prompts / "auditor.txt").read_text(encoding="utf-8")
        for placeholder in ["{job_description}", "{draft_cv}", "{candidate_skills}", "{skill_bridging_map}", "{strategy_info}"]:
            assert placeholder in auditor_text

        analyzer_text = (cv_prompts / "analyzer.txt").read_text(encoding="utf-8")
        assert "posting_organization_type" in analyzer_text
        assert "recruitment_agency_name" in analyzer_text

    def test_css_templates_enforce_outside_bullets_and_pagination_guards(self) -> None:
        """All 5 CSS templates must use list-style-position: outside and avoid orphan headings."""
        templates_dir = self.repo_root / "llm-wiki.template" / "templates"
        css_files = sorted(templates_dir.glob("*.css"))
        assert len(css_files) == 5

        for css_file in css_files:
            content = css_file.read_text(encoding="utf-8")
            assert "list-style-position: inside" not in content, f"{css_file.name} uses inside bullets"
            assert "list-style-position: outside" in content, f"{css_file.name} missing outside bullets"
            assert "page-break-after: avoid" in content, f"{css_file.name} missing page-break-after: avoid"
            assert "orphans:" in content, f"{css_file.name} missing orphans rule"
            assert "widows:" in content, f"{css_file.name} missing widows rule"

    def test_all_src_python_files_under_500_lines(self) -> None:
        """Enforce AGENTS.md mandate: no Python source file under src/ may exceed 500 lines."""
        src_dir = self.repo_root / "src"
        oversized: list[str] = []
        for py_file in sorted(src_dir.rglob("*.py")):
            line_count = len(py_file.read_text(encoding="utf-8").splitlines())
            if line_count > 500:
                oversized.append(f"{py_file.relative_to(self.repo_root)}: {line_count} lines (max 500)")

        assert oversized == [], "\n".join(oversized)

    def test_pure_pytest_and_monkeypatch_compliance_in_tests(self) -> None:
        """Enforce AGENTS.md mandate: zero unittest.TestCase subclasses or direct os.environ mutations in tests/."""
        tests_dir = self.repo_root / "tests"
        violations: list[str] = []
        for test_file in sorted(tests_dir.glob("*.py")):
            if test_file.name == "test_prompt_and_template_hygiene.py":
                continue
            content = test_file.read_text(encoding="utf-8")
            if "unittest.TestCase" in content:
                violations.append(f"{test_file.name}: inherits from unittest.TestCase")
            if re.search(r"os\.environ\s*\[.*?\]\s*=", content) or re.search(r"del\s+os\.environ", content):
                violations.append(f"{test_file.name}: mutates os.environ directly instead of using monkeypatch")

        assert violations == [], "\n".join(violations)

    def test_all_prompts_and_strategy_templates_are_pure_ascii(self) -> None:
        """Enforce 7-bit ASCII across all prompts and strategy/voice templates injected into LLMs."""
        targets: list[Path] = []
        targets.extend(sorted((self.repo_root / "src" / "prompts").rglob("*.txt")))
        targets.extend(sorted((self.repo_root / "llm-wiki.template" / "wiki" / "strategies").rglob("*.md")))
        voice_file = self.repo_root / "llm-wiki.template" / "wiki" / "voice" / "my-voice.md"
        if voice_file.exists():
            targets.append(voice_file)

        violations: list[str] = []
        for path in targets:
            text = path.read_text(encoding="utf-8")
            bad = sorted({ch for ch in text if ord(ch) >= 128})
            if bad:
                rel = path.relative_to(self.repo_root)
                violations.append(f"{rel} contains non-ASCII characters: {[hex(ord(c)) for c in bad]}")

        assert violations == [], "\n".join(violations)

    def test_zero_concrete_score_or_pass_literals_in_prompts(self) -> None:
        """Prevent echo-prone hardcoded score/pass integers or booleans inside prompt JSON examples."""
        violations: list[str] = []
        for path in sorted((self.repo_root / "src" / "prompts").rglob("*.txt")):
            text = path.read_text(encoding="utf-8")
            if re.search(r'"(?:score|total_score)"\s*:\s*\d+', text):
                violations.append(f"{path.relative_to(self.repo_root)} contains concrete numeric score in JSON")
            if re.search(r'"pass"\s*:\s*(?:true|false)\s*,', text):
                violations.append(f"{path.relative_to(self.repo_root)} contains concrete 'pass' boolean in JSON")

        assert violations == [], "\n".join(violations)

    def test_career_stream_and_employment_type_enum_parity(self) -> None:
        """Verify canonical career_stream and employment_type enums stay synchronized across schemas and prompts."""
        canonical_streams = ("professional_ic", "people_management", "executive", "operations_support")
        cv_prompts = self.repo_root / "src" / "prompts" / "cv_gen"
        for prompt_name in ("analyzer.txt", "drafter_system.txt", "auditor.txt"):
            text = (cv_prompts / prompt_name).read_text(encoding="utf-8")
            for stream in canonical_streams:
                assert stream in text, f"{prompt_name} missing canonical career_stream '{stream}'"

        drafter_text = (cv_prompts / "drafter_system.txt").read_text(encoding="utf-8")
        for emp_type in VALID_EMPLOYMENT_TYPES:
            assert emp_type in drafter_text, f"drafter_system.txt missing canonical employment_type '{emp_type}'"

    def test_strategy_template_frontmatter_schema_parity(self) -> None:
        """Verify all llm-wiki.template strategy files use canonical YAML frontmatter keys."""
        strategies_root = self.repo_root / "llm-wiki.template" / "wiki" / "strategies"
        canonical_streams = {"professional_ic", "people_management", "executive", "operations_support"}

        for loc_file in sorted((strategies_root / "locations").glob("*.md")):
            raw = loc_file.read_text(encoding="utf-8")
            fm_match = re.match(r"^---\n(.*?)\n---", raw, re.DOTALL)
            assert fm_match is not None, f"{loc_file.name} missing YAML frontmatter"
            fm = yaml.safe_load(fm_match.group(1))
            assert fm.get("type") == "strategy-location", f"{loc_file.name} must use type: strategy-location"
            assert isinstance(fm.get("regions"), list) and fm["regions"], f"{loc_file.name} missing regions list"
            assert isinstance(fm.get("aliases"), list) and fm["aliases"], f"{loc_file.name} missing aliases list"
            assert "is_fallback" in fm, f"{loc_file.name} missing is_fallback boolean"
            assert fm.get("page_limit_mode") in {"preferred", "hard"}, f"{loc_file.name} missing page_limit_mode"
            assert isinstance(fm.get("section_order"), list) and fm["section_order"], (
                f"{loc_file.name} missing section_order list"
            )
            ec_pol = fm.get("earlier_career_policy")
            assert isinstance(ec_pol, dict), f"{loc_file.name} missing earlier_career_policy mapping"
            assert ec_pol.get("render_mode") in {"omit", "relevant_only", "compact_bullets", "compact_h3"}

        for track_file in sorted((strategies_root / "tracks").glob("*.md")):
            raw = track_file.read_text(encoding="utf-8")
            fm_match = re.match(r"^---\n(.*?)\n---", raw, re.DOTALL)
            assert fm_match is not None, f"{track_file.name} missing YAML frontmatter"
            fm = yaml.safe_load(fm_match.group(1))
            assert fm.get("type") == "strategy-track", f"{track_file.name} must use type: strategy-track"
            assert fm.get("career_stream") in canonical_streams, f"{track_file.name} invalid career_stream"
            assert isinstance(fm.get("career_levels"), list) and fm["career_levels"], (
                f"{track_file.name} missing career_levels"
            )
            assert fm.get("concurrent_role_policy") in {"primary_focus", "highlight_ventures"}, (
                f"{track_file.name} missing concurrent_role_policy"
            )

    def test_all_sample_configs_define_all_pipeline_steps(self) -> None:
        """Every get_model_for_step('STEP') in src/ must be defined under STEPS in every config.*.yaml."""
        step_names: set[str] = set()
        step_re = re.compile(r'get_model_for_step\(\s*"([A-Z0-9_]+)"')
        for py_file in sorted((self.repo_root / "src").rglob("*.py")):
            step_names.update(step_re.findall(py_file.read_text(encoding="utf-8")))

        assert step_names, "Expected at least one get_model_for_step() call in src/"
        violations: list[str] = []
        for cfg_file in sorted(self.repo_root.glob("config.*.yaml")):
            loaded = yaml.safe_load(cfg_file.read_text(encoding="utf-8")) or {}
            defined_steps = set((loaded.get("STEPS") or {}).keys())
            missing = sorted(step_names - defined_steps)
            if missing:
                violations.append(f"{cfg_file.name} missing STEPS: {missing}")

        assert violations == [], "\n".join(violations)
