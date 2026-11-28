"""Deterministic, offline (<5s CPU) validation gate for lora-factory v2."""

from __future__ import annotations

import ast
import re
import subprocess
import sys
import time
from pathlib import Path

import yaml

from lora_factory.schemas import load_spec

REPO_ROOT = Path(__file__).resolve().parent.parent

REQUIRED_GOVERNANCE_FILES = (
    "GEMINI.md",
    "STATUS.md",
    ".agents/rules/gcp-finops.md",
    ".agents/rules/vision-tagging.md",
    ".agents/rules/trainer-batch.md",
    ".agents/workflows/jalon-suivant.md",
    ".agents/workflows/nouveau-filtre.md",
)

FORBIDDEN_IMPORTS = {
    "flask",
    "fastapi",
    "uvicorn",
    "starlette",
    "http.server",
    "aiohttp",
}

FORBIDDEN_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("Hardcoded Google API key", re.compile(r"AIza[0-9A-Za-z_\-]{35}")),
    ("Non-Vertex genai client (vertexai=False)", re.compile(r"vertexai\s*=\s*False")),
    ("Local docker build command", re.compile(r"\bdocker\s+build\b")),
)


def _check_governance_files() -> list[str]:
    errors: list[str] = []
    for rel_path in REQUIRED_GOVERNANCE_FILES:
        full_path = REPO_ROOT / rel_path
        if not full_path.is_file():
            errors.append(f"Missing governance file: {rel_path}")
    return errors


def _validate_frontmatter_file(path: Path) -> list[str]:
    errors: list[str] = []
    text = path.read_text(encoding="utf-8")
    rel = path.relative_to(REPO_ROOT)
    if not text.startswith("---\n"):
        return [f"{rel}: missing YAML frontmatter header '---'"]
    parts = text.split("---\n", 2)
    if len(parts) < 3:
        return [f"{rel}: unterminated YAML frontmatter block"]
    fm_block = parts[1]

    for idx, line in enumerate(fm_block.splitlines(), start=2):
        stripped = line.strip()
        if not stripped:
            continue
        if ":" not in stripped:
            errors.append(f"{rel}:{idx}: frontmatter line missing key: value separator")
            continue
        _, val = stripped.split(":", 1)
        val_stripped = val.strip()
        if not (val_stripped.startswith('"') and val_stripped.endswith('"')):
            errors.append(
                f"{rel}:{idx}: frontmatter value must be double-quoted to avoid YAML parse errors"
            )
        inner = val_stripped[1:-1]
        if ":" in inner:
            errors.append(f"{rel}:{idx}: avoid ':' inside frontmatter values")

    try:
        parsed = yaml.safe_load(fm_block)
    except yaml.YAMLError as exc:
        errors.append(f"{rel}: YAML frontmatter parse error: {exc}")
        return errors

    if not isinstance(parsed, dict) or not parsed:
        errors.append(f"{rel}: frontmatter must parse to a non-empty mapping")
    return errors


def _check_agent_frontmatter() -> list[str]:
    errors: list[str] = []
    for folder in (".agents/rules", ".agents/workflows"):
        directory = REPO_ROOT / folder
        if not directory.is_dir():
            errors.append(f"Missing directory: {folder}")
            continue
        md_files = sorted(directory.glob("*.md"))
        if not md_files:
            errors.append(f"No markdown files found in {folder}")
            continue
        for md_file in md_files:
            errors.extend(_validate_frontmatter_file(md_file))
    return errors


def _check_specs() -> list[str]:
    errors: list[str] = []
    specs_dir = REPO_ROOT / "specs"
    spec_files = sorted(specs_dir.glob("*.yaml")) if specs_dir.is_dir() else []
    if not spec_files:
        return ["No YAML spec files found in specs/"]
    for spec_path in spec_files:
        try:
            spec = load_spec(spec_path)
            if spec.training.provisioning_model != "SPOT":
                errors.append(f"{spec_path.name}: provisioning_model must be SPOT")
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{spec_path.relative_to(REPO_ROOT)}: {exc}")
    return errors


def _check_finops_static() -> list[str]:
    errors: list[str] = []
    self_path = Path(__file__).resolve()
    py_files = [
        p
        for base in (REPO_ROOT / "src", REPO_ROOT / "scripts")
        if base.is_dir()
        for p in sorted(base.rglob("*.py"))
        if p.resolve() != self_path
    ]
    for py_file in py_files:
        rel = py_file.relative_to(REPO_ROOT)
        content = py_file.read_text(encoding="utf-8")

        for label, pattern in FORBIDDEN_PATTERNS:
            if pattern.search(content):
                errors.append(f"{rel}: FinOps/architecture violation ({label})")

        try:
            tree = ast.parse(content, filename=str(py_file))
        except SyntaxError as exc:
            errors.append(f"{rel}: SyntaxError: {exc}")
            continue

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root_mod = alias.name.split(".")[0]
                    if alias.name in FORBIDDEN_IMPORTS or root_mod in FORBIDDEN_IMPORTS:
                        errors.append(f"{rel}: forbidden web server import '{alias.name}'")
            elif isinstance(node, ast.ImportFrom) and node.module:
                root_mod = node.module.split(".")[0]
                if node.module in FORBIDDEN_IMPORTS or root_mod in FORBIDDEN_IMPORTS:
                    errors.append(f"{rel}: forbidden web server import '{node.module}'")

    return errors


def _run_subprocess(cmd: list[str], label: str) -> tuple[bool, str]:
    proc = subprocess.run(
        cmd,
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    output = (proc.stdout + "\n" + proc.stderr).strip()
    if proc.returncode != 0:
        return False, f"{label} failed:\n{output}"
    return True, f"{label}: OK"


def main() -> int:
    start = time.perf_counter()
    failures: list[str] = []

    checks = (
        ("Governance files", _check_governance_files),
        ("Agent YAML frontmatter", _check_agent_frontmatter),
        ("YAML specs & FinOps contracts", _check_specs),
        ("Static FinOps & no-webserver scan", _check_finops_static),
    )

    for label, fn in checks:
        errs = fn()
        if errs:
            print(f"[FAIL] {label}")
            for err in errs:
                print(f"       - {err}")
            failures.extend(errs)
        else:
            print(f"[PASS] {label}")

    sub_checks = (
        ([sys.executable, "-m", "ruff", "check", "."], "ruff check"),
        ([sys.executable, "-m", "ruff", "format", "--check", "."], "ruff format --check"),
        ([sys.executable, "-m", "pytest", "-q"], "pytest"),
    )
    for cmd, label in sub_checks:
        ok, msg = _run_subprocess(cmd, label)
        if ok:
            print(f"[PASS] {label}")
        else:
            print(f"[FAIL] {msg}")
            failures.append(msg)

    elapsed = time.perf_counter() - start
    if failures:
        print(f"\nVERIFY GATE: FAILED ({len(failures)} issue(s)) in {elapsed:.2f}s")
        return 1

    print(f"\nVERIFY GATE: 100% GREEN in {elapsed:.2f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
