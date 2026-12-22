"""Pure O(N) STAR-block coalescing and internal wiki annotation cleanup helpers."""

from typing import Any

from generation.formatting import strip_wikilinks

_WIKI_STATUS_TAGS: frozenset[str] = frozenset(
    {"delivered", "delivered / in progress", "in progress", "planned", "wip", "ongoing", "draft"}
)
_CASE_STUDY_PREFIXES: tuple[str, ...] = ("case study:", "case studies:", "see:", "see also:")
_STAR_LABELS: tuple[str, ...] = ("situation", "task", "action", "result")


def _strip_case_study_tail(text: str) -> str:
    """Remove trailing Obsidian cross-reference notes like '*(Case studies: ...)*' without regex backtracking."""
    stripped = text.rstrip()
    if not stripped.endswith((")", ")*")):
        return stripped
    open_idx = stripped.rfind("(")
    if open_idx == -1:
        return stripped
    inner = stripped[open_idx + 1 :].lstrip().lower()
    if inner.startswith(_CASE_STUDY_PREFIXES):
        return stripped[:open_idx].rstrip("* \t")
    return stripped


def _strip_status_tag_prefix(cleaned: str) -> str:
    """Strip leading bracketed status tags like '`[Delivered / In Progress]`'."""
    while cleaned.startswith(("[", "`[")):
        close_idx = cleaned.find("]")
        if close_idx == -1:
            break
        open_idx = cleaned.find("[")
        tag_name = cleaned[open_idx + 1 : close_idx].strip().lower()
        if tag_name not in _WIKI_STATUS_TAGS and "delivered" not in tag_name:
            break
        cleaned = cleaned[close_idx + 1 :].lstrip("`: ").strip()
    return cleaned


def _strip_action_sublabel(cleaned: str) -> str:
    """Strip leading italic parenthetical sub-label like '*(Operating-Model Direction)*'."""
    if not cleaned.startswith("*("):
        return cleaned
    close_idx = cleaned.find(")*")
    if close_idx != -1 and close_idx < 80:
        return cleaned[close_idx + 2 :].strip()
    return cleaned


def parse_star_line(raw_bullet: str) -> tuple[str, str]:
    """Classify a bullet as STAR (situation/task/action/result) or plain and strip internal labels."""
    cleaned = _strip_case_study_tail(str(raw_bullet).strip())
    for prefix in ("- ", "* ", "• "):
        if cleaned.startswith(prefix):
            cleaned = cleaned[len(prefix) :].strip()
            break

    kind = "plain"
    trimmed = cleaned.lstrip("*` ").lower()
    for label in _STAR_LABELS:
        if trimmed.startswith(label):
            colon_idx = cleaned.find(":")
            if colon_idx != -1 and colon_idx < 16:
                kind = label
                cleaned = cleaned[colon_idx + 1 :].strip()
                break

    if kind in {"situation", "task"}:
        return kind, ""
    cleaned = _strip_action_sublabel(cleaned)
    cleaned = _strip_status_tag_prefix(cleaned)
    return kind, strip_wikilinks(cleaned).strip()


def coalesce_star_achievements(achievements: list[Any]) -> list[str]:
    """Merge paired STAR Action + Result sub-bullets into unified achievement claims; skip Situation/Task."""
    merged: list[str] = []
    pending_action = ""
    for raw in achievements:
        kind, text = parse_star_line(str(raw))
        if kind in {"situation", "task"} or not text:
            continue
        if kind == "action":
            if pending_action:
                merged.append(pending_action)
            pending_action = text
            continue
        if kind == "result" and pending_action:
            merged.append(f"{pending_action.rstrip()} {text}")
            pending_action = ""
            continue
        if pending_action:
            merged.append(pending_action)
            pending_action = ""
        merged.append(text)
    if pending_action:
        merged.append(pending_action)
    return merged
