"""Typer CLI entrypoint for lora-factory v2."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
from pydantic import ValidationError

from lora_factory import __version__
from lora_factory.schemas import load_spec

app = typer.Typer(
    name="lora-factory",
    help="Declarative LoRA factory CLI on Google Cloud (Vertex AI + Cloud Batch L4 Spot).",
    no_args_is_help=True,
)

SpecArg = Annotated[Path, typer.Argument(help="Path to a YAML filter specification file.")]


@app.command()
def version() -> None:
    """Display lora-factory version."""
    typer.echo(f"lora-factory {__version__}")


@app.command()
def validate(spec_path: SpecArg) -> None:
    """Validate a YAML filter specification against Pydantic v2 and FinOps contracts."""
    try:
        spec = load_spec(spec_path)
    except (FileNotFoundError, ValueError, ValidationError) as exc:
        typer.secho(f"INVALID SPEC ({spec_path}):\n{exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    targets = ", ".join(t.value for t in spec.training.targets)
    typer.secho(f"VALID SPEC: {spec.name}", fg=typer.colors.GREEN)
    typer.echo(f"  mode:          {spec.mode.value}")
    typer.echo(f"  trigger_word:  {spec.trigger_word}")
    typer.echo(f"  targets:       {targets}")
    typer.echo(
        f"  batch gpu:     {spec.training.machine_type} ({spec.training.provisioning_model}, "
        f"region={spec.training.gcp_region}, max={spec.training.max_run_duration_seconds}s)"
    )
    typer.echo(f"  blacklist:     {len(spec.audit.blacklist)} item(s)")


@app.command()
def extract(spec_path: SpecArg) -> None:
    """Extract multi-scale visual crops via Vertex AI Gemini Flash (Jalon 1)."""
    _ = load_spec(spec_path)
    typer.secho("`extract` sera implemente au Jalon 1.", fg=typer.colors.YELLOW, err=True)
    raise typer.Exit(code=2)


@app.command()
def caption(spec_path: SpecArg) -> None:
    """Generate differential captions with statistical anti-leak audit (Jalon 2)."""
    _ = load_spec(spec_path)
    typer.secho("`caption` sera implemente au Jalon 2.", fg=typer.colors.YELLOW, err=True)
    raise typer.Exit(code=2)


@app.command()
def audit(spec_path: SpecArg) -> None:
    """Render static serverless audit_report.html (Jalon 1)."""
    _ = load_spec(spec_path)
    typer.secho("`audit` sera implemente au Jalon 1.", fg=typer.colors.YELLOW, err=True)
    raise typer.Exit(code=2)


@app.command()
def train(spec_path: SpecArg) -> None:
    """Sync dataset to GCS and launch Cloud Batch L4 Spot ai-toolkit job (Jalon 3)."""
    _ = load_spec(spec_path)
    typer.secho("`train` sera implemente au Jalon 3.", fg=typer.colors.YELLOW, err=True)
    raise typer.Exit(code=2)
