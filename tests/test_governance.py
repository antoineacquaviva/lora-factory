"""Tests for repository governance files and Antigravity YAML frontmatter hygiene."""

from __future__ import annotations

from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_agent_rules_and_workflows_have_clean_yaml_frontmatter() -> None:
    targets = [
        REPO_ROOT / ".agents" / "rules" / "gcp-finops.md",
        REPO_ROOT / ".agents" / "rules" / "vision-tagging.md",
        REPO_ROOT / ".agents" / "rules" / "trainer-batch.md",
        REPO_ROOT / ".agents" / "workflows" / "jalon-suivant.md",
        REPO_ROOT / ".agents" / "workflows" / "nouveau-filtre.md",
    ]
    for path in targets:
        assert path.is_file(), f"Missing file: {path}"
        content = path.read_text(encoding="utf-8")
        assert content.startswith("---\n")
        parts = content.split("---\n", 2)
        assert len(parts) == 3
        fm_raw = parts[1]
        for line in fm_raw.splitlines():
            if not line.strip():
                continue
            _, value = line.split(":", 1)
            value = value.strip()
            assert value.startswith('"') and value.endswith('"'), (
                f"Unquoted value in {path}: {line}"
            )
            assert ":" not in value[1:-1], f"Colon inside frontmatter value in {path}: {line}"
        parsed = yaml.safe_load(fm_raw)
        assert isinstance(parsed, dict)
        assert "description" in parsed
