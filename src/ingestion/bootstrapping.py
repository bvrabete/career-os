"""Bootstrapping logic for initial Wiki folder structures and template assets."""
import logging
import shutil
from pathlib import Path

SCHEMA_MD = "schema.md"
MAPPINGS_FILE_NAME = "mappings.md"
APPLICATIONS_FILE_NAME = "applications.yaml"
LLM_WIKI_TEMPLATE_DIR = "llm-wiki.template"
LOG_MD = "log.md"


def is_wiki_initialized(wiki_dir: Path) -> bool:
    """Checks whether the wiki directory contains the required initialized structure and schema."""
    if not wiki_dir.exists():
        return False
    wiki_root = wiki_dir / "wiki"
    if not wiki_root.is_dir():
        return False
    schema_exists = (wiki_dir / SCHEMA_MD).exists() or (wiki_root / SCHEMA_MD).exists()
    return schema_exists


def _bootstrap_subdirs(wiki_root: Path) -> None:
    """Create all standard subdirectories under the wiki root with .gitkeep placeholders."""
    subdirs = [
        "experiences", "education", "entities", "projects", "skills", "languages",
        "sources", "concepts", "notes", "patents", "publications",
        "strategies", "queries", "media", "cover-letters", "case-studies", "voice"
    ]
    for subdir in subdirs:
        folder = wiki_root / subdir
        folder.mkdir(parents=True, exist_ok=True)
        gitkeep = folder / ".gitkeep"
        if not gitkeep.exists() and not any(folder.iterdir()):
            gitkeep.touch()


def _copy_or_write_template(
    target_path: Path,
    candidate_sources: list[Path],
    fallback_content: str | None = None,
    fallback_log: str | None = None,
) -> None:
    """Copy the first existing template source to target_path, or write fallback_content if provided."""
    if target_path.exists():
        return
    for src in candidate_sources:
        if not src.exists():
            continue
        try:
            shutil.copy(src, target_path)
            logging.info(f"Copied {target_path.name} template from {src}")
            return
        except Exception as e:
            logging.warning(f"Failed to copy {target_path.name} from {src}: {e}")
    if fallback_content is not None and not target_path.exists():
        target_path.write_text(fallback_content, encoding="utf-8")
        if fallback_log:
            logging.info(fallback_log)


def _bootstrap_templates_and_schema(wiki_dir: Path, wiki_root: Path) -> None:
    """Bootstrap schemas, mappings, and log file."""
    repo_root = Path(__file__).resolve().parent.parent.parent
    repo_llm_wiki = repo_root / LLM_WIKI_TEMPLATE_DIR

    _copy_or_write_template(
        wiki_dir / SCHEMA_MD,
        [repo_llm_wiki / SCHEMA_MD, repo_root / "templates" / SCHEMA_MD],
        fallback_content="# Wiki Schema\n\nEmpty placeholder schema.\n",
    )

    mappings_fallback = """# Entity Aliases & Mappings

Use this file to define known typos, variations, and aliases for entities in the Knowledge Graph.
The LLM Wiki tool must consult this file during ingestion to prevent duplicate or erroneous entity creation.

## Organization Mappings

- **Canonical:** [[example-corporation]]
  - Aliases: `Example Corp`, `Example Inc`, `Example`
"""
    _copy_or_write_template(
        wiki_dir / MAPPINGS_FILE_NAME,
        [repo_llm_wiki / MAPPINGS_FILE_NAME],
        fallback_content=mappings_fallback,
        fallback_log="Created clean, generic mappings.md template (fallback)",
    )

    _copy_or_write_template(
        wiki_dir / LOG_MD,
        [repo_llm_wiki / LOG_MD, repo_llm_wiki / "wiki" / LOG_MD],
        fallback_content="# Wiki Activity Log\n\nAll ingestion actions are logged here.\n",
        fallback_log=f"Created default {LOG_MD} (fallback)",
    )

    _copy_or_write_template(
        wiki_dir / "purpose.md",
        [repo_llm_wiki / "purpose.md"],
    )


def _bootstrap_css_templates(wiki_dir: Path) -> None:
    """Bootstrap default CSS templates from the repository."""
    repo_templates_dir = Path(__file__).resolve().parent.parent.parent / LLM_WIKI_TEMPLATE_DIR / "templates"
    if not repo_templates_dir.exists():
        repo_templates_dir = Path(__file__).resolve().parent.parent.parent / "llm-wiki" / "templates"
    if not repo_templates_dir.exists():
        repo_templates_dir = Path(__file__).resolve().parent.parent.parent / "templates"
    target_templates_dir = wiki_dir / "templates"
    if repo_templates_dir.exists():
        target_templates_dir.mkdir(parents=True, exist_ok=True)
        for css_file in repo_templates_dir.glob("*.css"):
            if css_file.name == SCHEMA_MD:
                continue
            target_css = target_templates_dir / css_file.name
            if not target_css.exists():
                try:
                    shutil.copy(css_file, target_css)
                    logging.info(f"Bootstrapped CSS template: {css_file.name}")
                except Exception as e:
                    logging.warning(
                        f"Failed to copy CSS template {css_file.name}: {e}")


def _bootstrap_strategies(wiki_root: Path) -> None:
    """Bootstrap default regional and track strategies from the template directory."""
    repo_strategies_dir = Path(__file__).resolve().parent.parent.parent / LLM_WIKI_TEMPLATE_DIR / "wiki" / "strategies"
    if not repo_strategies_dir.exists():
        repo_strategies_dir = Path(__file__).resolve().parent.parent.parent / "llm-wiki" / "wiki" / "strategies"
    target_strategies_dir = wiki_root / "strategies"

    if repo_strategies_dir.exists():
        target_strategies_dir.mkdir(parents=True, exist_ok=True)
        for strategy_file in repo_strategies_dir.rglob("*.md"):
            rel_path = strategy_file.relative_to(repo_strategies_dir)
            target_file = target_strategies_dir / rel_path
            if not target_file.exists():
                try:
                    target_file.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy(strategy_file, target_file)
                    logging.info(f"Bootstrapped strategy: {rel_path}")
                except Exception as e:
                    logging.warning(f"Failed to copy strategy template {rel_path}: {e}")


def _bootstrap_voice(wiki_root: Path) -> None:
    """Bootstrap generic voice template if absent."""
    repo_voice = Path(__file__).resolve().parent.parent.parent / LLM_WIKI_TEMPLATE_DIR / "wiki" / "voice" / "my-voice.md"
    target_voice = wiki_root / "voice" / "my-voice.md"
    if not target_voice.exists() and repo_voice.exists():
        try:
            target_voice.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(repo_voice, target_voice)
            logging.info("Bootstrapped my-voice.md template")
        except Exception as e:
            logging.warning(f"Failed to copy voice template: {e}")


def _bootstrap_crm(wiki_root: Path) -> None:
    """Bootstrap applications/ directory and applications/applications.yaml CRM registry if missing."""
    apps_dir = wiki_root.parent / "applications"
    apps_dir.mkdir(parents=True, exist_ok=True)
    target_crm = apps_dir / APPLICATIONS_FILE_NAME
    if not target_crm.exists():
        crm_content = (
            "# CareerOS Applications CRM Registry\n"
            "# Tracks all generated CVs and application outcomes.\n"
            "applications: []\n"
        )
        target_crm.write_text(crm_content, encoding="utf-8")
        logging.info("Bootstrapped empty applications/applications.yaml CRM registry")

    repo_obsidian = Path(__file__).resolve().parent.parent.parent / LLM_WIKI_TEMPLATE_DIR / ".obsidian" / "graph.json"
    target_obsidian = wiki_root.parent / ".obsidian" / "graph.json"
    if not target_obsidian.exists() and repo_obsidian.exists():
        try:
            target_obsidian.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(repo_obsidian, target_obsidian)
        except Exception as e:
            logging.warning(f"Failed to copy .obsidian/graph.json: {e}")


def bootstrap_wiki_structure(wiki_dir: Path, force: bool = False) -> None:
    """Seed directory structure, schema.md, mappings, and templates if empty, missing, or forced."""
    wiki_root = wiki_dir / "wiki"

    needs_bootstrap = (
        force
        or not wiki_dir.exists()
        or not wiki_root.exists()
        or not any(wiki_root.iterdir() if wiki_root.exists() else [])
    )

    if not needs_bootstrap:
        return

    logging.info(f"--- BOOTSTRAPPING WIKI STRUCTURE AT {wiki_dir} ---")
    wiki_dir.mkdir(parents=True, exist_ok=True)
    wiki_root.mkdir(parents=True, exist_ok=True)

    _bootstrap_subdirs(wiki_root)
    _bootstrap_templates_and_schema(wiki_dir, wiki_root)
    _bootstrap_css_templates(wiki_dir)
    _bootstrap_strategies(wiki_root)
    _bootstrap_voice(wiki_root)
    _bootstrap_crm(wiki_root)
