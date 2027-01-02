"""Exact raw-file character/line span extraction and snapshot resolution helpers for Stage 2A bundles."""

from dataclasses import dataclass, field
from difflib import SequenceMatcher
from hashlib import sha256
from pathlib import Path
import re

from kb_validate_body import (
    ATTRIBUTION_TAG_RE,
    BULLET_START_RE,
    HEADING_RE,
    STATUS_TAG_RE,
    extract_tenure_tag_tokens,
)
from schemas.assessment_models import (
    AssessmentSourcePassage,
    EvidenceAssessmentLink,
    PassageSourceKind,
    RoleMembership,
)
from utils import validate_path

NARRATIVE_HEADING_RE = re.compile(r"^narrative\s*&\s*reflections$", re.IGNORECASE)


def sha256_text(text: str) -> str:
    """Return lowercase SHA-256 hex digest of UTF-8 text."""
    return sha256(text.encode("utf-8")).hexdigest()


def make_passage_id(
    bundle_role_slug: str,
    snapshot_rel_path: str,
    section_path: list[str],
    start_char: int,
    end_char: int,
    verbatim_text: str,
) -> str:
    """Build deterministic passage_id unique across duplicate text, nested headings, and reordered sections."""
    payload = (
        f"{bundle_role_slug}::{snapshot_rel_path}::{' > '.join(section_path)}::"
        f"{start_char}:{end_char}::{verbatim_text}"
    )
    return "psg_" + sha256(payload.encode("utf-8")).hexdigest()[:16]


def build_line_offsets(raw_text: str) -> list[tuple[int, int, int, str]]:
    """Return list of (1-indexed line_no, start_char, end_char_without_eol, line_content_without_eol)."""
    rows: list[tuple[int, int, int, str]] = []
    pos = 0
    for idx, raw_line in enumerate(raw_text.splitlines(keepends=True), start=1):
        stripped_eol = raw_line.rstrip("\r\n")
        rows.append((idx, pos, pos + len(stripped_eol), stripped_eol))
        pos += len(raw_line)
    return rows


def find_frontmatter_end_line(line_rows: list[tuple[int, int, int, str]]) -> int:
    """Return the 1-indexed line number of the closing '---' frontmatter fence, or 0 if none."""
    if not line_rows or line_rows[0][3].strip() != "---":
        return 0
    for line_no, _s, _e, content in line_rows[1:]:
        if content.strip() == "---":
            return line_no
    return 0


def locate_context_card_yaml_span(
    raw_text: str,
    line_rows: list[tuple[int, int, int, str]],
) -> tuple[int, int, int, int]:
    """Return (start_line, end_line, start_char, end_char) of the raw YAML 'context_card:' block."""
    fm_end = find_frontmatter_end_line(line_rows)
    if fm_end <= 1:
        raise ValueError("Cannot locate YAML frontmatter block for context_card.")
    start_idx: int | None = None
    for idx in range(1, fm_end - 1):
        if re.match(r"^context_card\s*:", line_rows[idx][3]):
            start_idx = idx
            break
    if start_idx is None:
        raise ValueError("Cannot locate raw 'context_card:' block in YAML frontmatter.")
    end_idx = start_idx
    for idx in range(start_idx + 1, fm_end - 1):
        content = line_rows[idx][3]
        if content.strip() and not content[0].isspace():
            break
        if content.strip():
            end_idx = idx
    start_line, start_char, _, _ = line_rows[start_idx]
    end_line, _, end_char, _ = line_rows[end_idx]
    if not raw_text[start_char:end_char].strip():
        raise ValueError("Located context_card YAML span is empty.")
    return start_line, end_line, start_char, end_char


def classify_linked_section_kind(section_path: list[str]) -> PassageSourceKind:
    """Map an H2 heading inside a linked asset to its canonical PassageSourceKind."""
    h2 = ""
    for heading in section_path:
        if heading.startswith("## "):
            h2 = heading[3:].strip().lower()
            break
    mapping: dict[str, PassageSourceKind] = {
        "context & system overview": "linked_overview",
        "overview": "linked_overview",
        "abstract": "linked_overview",
        "summary": "linked_overview",
        "candidate contributions": "linked_candidate_contributions",
        "contribution & outcomes": "linked_candidate_contributions",
        "quantified impact & results": "linked_impact",
        "team, partner & limitations": "linked_team_limitations",
        "technical architecture": "linked_architecture",
        "tech stack & architecture": "linked_architecture",
    }
    return mapping.get(h2, "linked_other")


def extract_inline_tags(text: str) -> tuple[str | None, str | None]:
    """Parse canonical [status: ...] and [attribution: ...] tags from a passage's first line."""
    first_line = text.splitlines()[0] if text else ""
    s_match = STATUS_TAG_RE.search(first_line)
    a_match = ATTRIBUTION_TAG_RE.search(first_line)
    return (
        s_match.group(1).lower() if s_match else None,
        a_match.group(1).lower() if a_match else None,
    )


def resolve_passage_tenure_membership(
    section_path: list[str],
    verbatim_text: str,
    asset_role_slugs: list[str],
    bundle_role_slug: str,
) -> tuple[list[str], RoleMembership]:
    """Resolve authoritative passage-level role slugs and RoleMembership without inferring from prose."""
    if len(asset_role_slugs) <= 1:
        if asset_role_slugs == [bundle_role_slug]:
            return [bundle_role_slug], "current_role"
        if asset_role_slugs:
            return list(asset_role_slugs), "other_role"
        return [], "unknown"

    first_line = verbatim_text.splitlines()[0] if verbatim_text else ""
    tokens = extract_tenure_tag_tokens(first_line)
    if tokens is None:
        for heading in reversed(section_path):
            tokens = extract_tenure_tag_tokens(heading)
            if tokens is not None:
                break
    if not tokens or "unknown" in tokens:
        return [], "unknown"
    if "shared" in tokens:
        return list(asset_role_slugs), "cross_tenure_shared"
    if bundle_role_slug.lower() in tokens:
        return list(tokens), "current_role"
    return list(tokens), "other_role"


@dataclass
class _BlockScanState:
    """Mutable cursor for extracting exact character spans of Markdown blocks."""

    raw_text: str
    exclude_narrative: bool
    blocks: list[tuple[list[str], int, int, int, int]] = field(default_factory=list)
    excluded_headings: list[str] = field(default_factory=list)
    heading_stack: list[tuple[int, str]] = field(default_factory=list)
    in_fence: bool = False
    skip_level: int | None = None
    cur_kind: str = ""
    cur_start_line: int = 0
    cur_end_line: int = 0
    cur_start_char: int = 0
    cur_end_char: int = 0
    cur_section_path: list[str] = field(default_factory=list)

    def flush(self) -> None:
        if self.cur_kind and self.cur_end_char > self.cur_start_char:
            if self.raw_text[self.cur_start_char : self.cur_end_char].strip():
                self.blocks.append(
                    (
                        list(self.cur_section_path),
                        self.cur_start_line,
                        self.cur_end_line,
                        self.cur_start_char,
                        self.cur_end_char,
                    )
                )
        self.cur_kind = ""

    def current_path(self) -> list[str]:
        return [text for _lvl, text in self.heading_stack] or ["(document root)"]

    def handle_heading(self, level: int, title: str) -> None:
        self.flush()
        if self.skip_level is not None and level <= self.skip_level:
            self.skip_level = None
        self.heading_stack = [(h_lvl, h_txt) for h_lvl, h_txt in self.heading_stack if h_lvl < level]
        self.heading_stack.append((level, f"{'#' * level} {title}"))
        if self.exclude_narrative and level == 2 and NARRATIVE_HEADING_RE.match(title):
            self.skip_level = level
            self.excluded_headings.append(f"## {title}")

    def handle_body_line(self, line_no: int, s_char: int, e_char: int, content: str) -> None:
        if not content[0].isspace() and BULLET_START_RE.match(content):
            self.flush()
            self.cur_kind = "bullet"
            self.cur_start_line, self.cur_end_line = line_no, line_no
            self.cur_start_char, self.cur_end_char = s_char, e_char
            self.cur_section_path = self.current_path()
            return
        if self.cur_kind == "bullet" and content[0].isspace():
            self.cur_end_line, self.cur_end_char = line_no, e_char
            return
        if self.cur_kind == "bullet":
            self.flush()
        if not self.cur_kind:
            self.cur_kind = "paragraph"
            self.cur_start_line, self.cur_start_char = line_no, s_char
            self.cur_section_path = self.current_path()
        self.cur_end_line, self.cur_end_char = line_no, e_char


def extract_markdown_blocks(
    raw_text: str,
    line_rows: list[tuple[int, int, int, str]],
    start_after_line: int,
    exclude_narrative: bool = False,
) -> tuple[list[tuple[list[str], int, int, int, int]], list[str]]:
    """Extract verbatim claim-bearing block spans (section_path, start_line, end_line, start_char, end_char)."""
    state = _BlockScanState(raw_text=raw_text, exclude_narrative=exclude_narrative)
    for line_no, s_char, e_char, content in line_rows:
        if line_no <= start_after_line:
            continue
        stripped = content.strip()
        if stripped.startswith("```"):
            state.in_fence = not state.in_fence
            if state.cur_kind:
                state.cur_end_line, state.cur_end_char = line_no, e_char
            continue
        if state.in_fence:
            if state.cur_kind:
                state.cur_end_line, state.cur_end_char = line_no, e_char
            continue
        h_match = HEADING_RE.match(content)
        if h_match:
            state.handle_heading(len(h_match.group(1)), h_match.group(2).strip())
            continue
        if state.skip_level is not None:
            continue
        if not stripped or stripped == "---":
            state.flush()
            continue
        state.handle_body_line(line_no, s_char, e_char, content)
    state.flush()
    return state.blocks, state.excluded_headings


def resolve_passage_from_snapshot(run_dir: Path, passage: AssessmentSourcePassage) -> str:
    """Resolve a passage's exact character span from the saved run snapshot and assert verbatim equality."""
    safe_file = validate_path(run_dir / passage.snapshot_rel_path)
    raw_text = safe_file.read_text(encoding="utf-8")
    extracted = raw_text[passage.start_char : passage.end_char]
    if extracted != passage.verbatim_text:
        raise ValueError(
            f"Snapshot span mismatch for passage '{passage.passage_id}' at {passage.source_ref}."
        )
    return extracted


def _strip_markdown_inline_markers(text: str) -> str:
    return re.sub(r"\*\*|\*|`|__", "", text)


def _normalize_excerpt_text(text: str) -> str:
    cleaned = " ".join(text.split()).strip()
    cleaned = cleaned.strip("\"'`")
    while cleaned.startswith("...") or cleaned.startswith("…"):
        cleaned = cleaned.lstrip(".…").strip()
    while cleaned.endswith("...") or cleaned.endswith("…"):
        cleaned = cleaned.rstrip(".…").strip()
    return " ".join(_strip_markdown_inline_markers(cleaned).split())


def _segments_match_in_order(segments: list[str], passage_lower: str) -> bool:
    """Return True if all non-empty segments (>=8 chars) appear verbatim and in order inside passage_lower."""
    if len(segments) < 2 or any(len(seg) < 8 for seg in segments):
        return False
    cursor = 0
    for seg in segments:
        idx = passage_lower.find(seg, cursor)
        if idx == -1:
            return False
        cursor = idx + len(seg)
    return True


def _excerpt_token_similarity(excerpt_lower: str, passage_lower: str) -> float:
    """Return mean best token similarity (0.0-1.0) of excerpt words against passage words."""
    excerpt_tokens = re.findall(r"[a-z0-9]+", excerpt_lower)
    passage_tokens = set(re.findall(r"[a-z0-9]+", passage_lower))
    if not excerpt_tokens or not passage_tokens:
        return 0.0
    total = 0.0
    for tok in excerpt_tokens:
        if tok in passage_tokens:
            total += 1.0
        else:
            total += max(SequenceMatcher(None, tok, ptok).ratio() for ptok in passage_tokens)
    return total / len(excerpt_tokens)


def verify_quoted_excerpt(
    link: EvidenceAssessmentLink,
    passage: AssessmentSourcePassage,
    req_id: str,
    passages_by_id: dict[str, AssessmentSourcePassage] | None = None,
) -> None:
    """Verify quoted_excerpt anchors to the cited passage (>=85% similarity, no neighbor-passage drift)."""
    excerpt_norm = _normalize_excerpt_text(link.quoted_excerpt)
    if len(excerpt_norm) < 3:
        raise ValueError(
            f"Requirement '{req_id}' passage '{link.passage_id}' quoted_excerpt is too short: '{link.quoted_excerpt}'."
        )
    passage_norm = " ".join(_strip_markdown_inline_markers(passage.verbatim_text).split())
    passage_lower = passage_norm.lower()
    excerpt_lower = excerpt_norm.lower()
    if excerpt_lower in passage_lower:
        return
    passage_no_parens = " ".join(re.sub(r"\([^)]*\)", " ", passage_norm).split()).lower()
    if excerpt_lower in passage_no_parens:
        return
    segments = [seg.strip() for seg in re.split(r"\s*(?:\.\.\.|…|,)\s*", excerpt_lower) if seg.strip()]
    if _segments_match_in_order(segments, passage_lower) or _segments_match_in_order(segments, passage_no_parens):
        return
    cited_sim = _excerpt_token_similarity(excerpt_lower, passage_lower)
    if cited_sim >= 0.85:
        if passages_by_id:
            for other_id, other in passages_by_id.items():
                if other_id == link.passage_id:
                    continue
                other_lower = " ".join(_strip_markdown_inline_markers(other.verbatim_text).split()).lower()
                if excerpt_lower in other_lower:
                    raise ValueError(
                        f"Requirement '{req_id}' passage '{link.passage_id}' ({passage.source_ref}) "
                        f"quoted_excerpt matches other passage '{other_id}' ({other.source_ref}) verbatim: "
                        f"'{link.quoted_excerpt}'."
                    )
        return
    raise ValueError(
        f"Requirement '{req_id}' passage '{link.passage_id}' ({passage.source_ref}) quoted_excerpt "
        f"not found in cited passage (similarity={cited_sim:.0%} < 85%): '{link.quoted_excerpt}'."
    )
