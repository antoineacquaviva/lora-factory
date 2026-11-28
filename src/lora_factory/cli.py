"""Typer CLI entrypoint for lora-factory v2."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Annotated

import typer
from pydantic import ValidationError

from lora_factory import __version__
from lora_factory.apply import parse_strengths, run_apply
from lora_factory.audit import generate_audit_report
from lora_factory.caption import run_captioning
from lora_factory.dataset import export_dataset
from lora_factory.extract import run_extraction
from lora_factory.schemas import CropScale, load_spec
from lora_factory.train import pull_training_outputs, run_training, submit_cloud_build

app = typer.Typer(
    name="lora-factory",
    help="Declarative LoRA factory CLI on Google Cloud (Vertex AI + Cloud Batch L4 Spot).",
    no_args_is_help=True,
)

SpecArg = Annotated[Path, typer.Argument(help="Path to a YAML filter specification file.")]
ProjectOpt = Annotated[
    str | None,
    typer.Option("--project", help="Optional GCP project ID override (defaults to ADC)."),
]
ExportOpt = Annotated[
    bool,
    typer.Option(
        "--export/--no-export",
        help="Automatically export clean ai-toolkit dataset after captioning.",
    ),
]
SmokeTestOpt = Annotated[
    bool,
    typer.Option(
        "--smoke-test",
        help="Run a minimal 50-step smoke test (maxRunDuration <= 1800s) before full training.",
    ),
]
DryRunOpt = Annotated[
    bool,
    typer.Option(
        "--dry-run",
        help="Generate ai-toolkit YAMLs and Cloud Batch JSON without submitting a GPU job.",
    ),
]
SyncOpt = Annotated[
    bool,
    typer.Option("--sync/--no-sync", help="Synchronize dataset and configs to GCS via rsync."),
]
TagOpt = Annotated[
    str,
    typer.Option("--tag", help="Artifact Registry tag for the ai-toolkit worker image."),
]
RegionOpt = Annotated[
    str,
    typer.Option("--region", help="GCP region for Artifact Registry and GPU training."),
]
RepoOpt = Annotated[
    str,
    typer.Option("--repo", help="Artifact Registry Docker repository name."),
]


def _load_or_exit(spec_path: Path):
    try:
        return load_spec(spec_path)
    except (FileNotFoundError, ValueError, ValidationError) as exc:
        typer.secho(f"INVALID SPEC ({spec_path}):\n{exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc


@app.command()
def version() -> None:
    """Display lora-factory version."""
    typer.echo(f"lora-factory {__version__}")


@app.command()
def validate(spec_path: SpecArg) -> None:
    """Validate a YAML filter specification against Pydantic v2 and FinOps contracts."""
    spec = _load_or_exit(spec_path)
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
def extract(spec_path: SpecArg, project: ProjectOpt = None) -> None:
    """Extract multi-scale visual crops via Vertex AI Gemini Flash + Pillow bucketing."""
    spec = _load_or_exit(spec_path)
    start = time.perf_counter()
    try:
        manifest = run_extraction(spec, project_id=project)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        typer.secho(f"EXTRACT FAILED: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    elapsed = time.perf_counter() - start
    kept = [c for c in manifest.crops if c.kept and not c.blacklisted]
    kept_full = sum(1 for c in kept if c.scale is CropScale.FULL_SHOT)
    kept_detail = sum(1 for c in kept if c.scale is CropScale.DETAIL_CROP)
    dropped = sum(1 for c in manifest.crops if not c.kept)

    typer.secho(f"EXTRACT COMPLETE: {spec.name} ({elapsed:.2f}s)", fg=typer.colors.GREEN)
    typer.echo(f"  source images: {len(manifest.source_images)}")
    typer.echo(f"  active crops:  {len(kept)} (full={kept_full}, detail={kept_detail})")
    typer.echo(f"  dropped:       {dropped}")
    typer.echo(f"  manifest:      {spec.run_dir() / 'manifest.json'}")


@app.command()
def caption(
    spec_path: SpecArg,
    project: ProjectOpt = None,
    export: ExportOpt = True,
) -> None:
    """Generate differential captions with statistical anti-leak audit and dataset export."""
    spec = _load_or_exit(spec_path)
    start = time.perf_counter()
    try:
        manifest, export_report = run_captioning(spec, project_id=project, export=export)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        typer.secho(f"CAPTION FAILED: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    elapsed = time.perf_counter() - start
    flagged = [s for s in manifest.token_stats if s.flagged_leak]
    purged = [s for s in flagged if s.purged]

    typer.secho(f"CAPTION COMPLETE: {spec.name} ({elapsed:.2f}s)", fg=typer.colors.GREEN)
    typer.echo(f"  mode:          {spec.mode.value}")
    typer.echo(f"  captioned:     {len(manifest.captions)} crop(s)")
    thresh = spec.captioning.leak_frequency_threshold
    typer.echo(f"  anti-leak:     {len(flagged)} flagged (> {thresh:.0%}), {len(purged)} purged")
    if flagged:
        top_leaks = ", ".join(f"{s.token} ({s.document_frequency:.0%})" for s in flagged[:8])
        typer.echo(f"  leak tokens:   {top_leaks}")
    if export_report is not None:
        typer.echo(
            f"  dataset:       {export_report.dataset_dir} "
            f"({export_report.exported_count} pairs exported)"
        )


@app.command()
def export(spec_path: SpecArg) -> None:
    """Re-export clean ai-toolkit image+txt dataset after YAML blacklist edits."""
    spec = _load_or_exit(spec_path)
    start = time.perf_counter()
    try:
        report = export_dataset(spec)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        typer.secho(f"EXPORT FAILED: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    elapsed_ms = (time.perf_counter() - start) * 1000.0
    typer.secho(
        f"EXPORT COMPLETE: {report.dataset_dir} ({elapsed_ms:.0f} ms)", fg=typer.colors.GREEN
    )
    typer.echo(
        f"  pairs:         {report.exported_count} "
        f"(full={report.full_shot_count}, detail={report.detail_crop_count})"
    )
    typer.echo(
        f"  skipped:       blacklisted={report.skipped_blacklisted}, "
        f"uncaptioned={report.skipped_uncaptioned}"
    )


@app.command()
def audit(spec_path: SpecArg) -> None:
    """Render standalone static audit_report.html and sync YAML blacklist (<=1s)."""
    spec = _load_or_exit(spec_path)
    start = time.perf_counter()
    try:
        output_path, manifest = generate_audit_report(spec)
    except (FileNotFoundError, ValueError) as exc:
        typer.secho(f"AUDIT FAILED: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    elapsed_ms = (time.perf_counter() - start) * 1000.0
    active = sum(1 for c in manifest.crops if c.kept and not c.blacklisted)
    blacklisted = sum(1 for c in manifest.crops if c.kept and c.blacklisted)
    typer.secho(f"AUDIT GENERATED: {output_path} ({elapsed_ms:.0f} ms)", fg=typer.colors.GREEN)
    typer.echo(f"  active crops:  {active} | blacklisted: {blacklisted}")


@app.command(name="build-worker")
def build_worker(
    project: ProjectOpt = None,
    region: RegionOpt = "europe-west4",
    repo: RepoOpt = "lora-factory",
    tag: TagOpt = "latest",
) -> None:
    """Build and push the ai-toolkit worker image remotely via Google Cloud Build."""
    start = time.perf_counter()
    repo_root = Path.cwd()
    try:
        image_uri = submit_cloud_build(
            repo_root,
            project_id=project,
            region=region,
            repo=repo,
            tag=tag,
        )
    except (FileNotFoundError, RuntimeError) as exc:
        typer.secho(f"CLOUD BUILD FAILED: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    elapsed = time.perf_counter() - start
    typer.secho(f"WORKER IMAGE READY: {image_uri} ({elapsed:.1f}s)", fg=typer.colors.GREEN)


@app.command()
def train(
    spec_path: SpecArg,
    project: ProjectOpt = None,
    smoke_test: SmokeTestOpt = False,
    dry_run: DryRunOpt = False,
    sync: SyncOpt = True,
    tag: TagOpt = "latest",
) -> None:
    """Sync dataset to GCS and launch Cloud Batch L4 Spot ai-toolkit training job."""
    spec = _load_or_exit(spec_path)
    try:
        plan = run_training(
            spec,
            project_id=project,
            smoke_test=smoke_test,
            dry_run=dry_run,
            sync_gcs=sync,
            image_tag=tag,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        typer.secho(f"TRAIN FAILED: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    status_label = (
        "SUBMITTED" if plan.submitted else ("DRY-RUN READY" if dry_run else "BLOCKED (GPU QUOTA)")
    )
    color = typer.colors.GREEN if plan.submitted or dry_run else typer.colors.YELLOW
    typer.secho(f"TRAIN {status_label}: {plan.job_id}", fg=color)
    typer.echo(f"  region / gpu:  {plan.region} | g2-standard-8 (1x nvidia-l4, SPOT)")
    typer.echo(
        f"  steps / cap:   {plan.effective_steps} steps | max={plan.max_run_duration_seconds}s"
    )
    typer.echo(f"  worker image:  {plan.image_uri}")
    typer.echo(f"  gcs run uri:   {plan.gcs_run_uri} (synced={plan.synced_to_gcs})")
    typer.echo(f"  batch config:  {plan.batch_job_path}")
    typer.echo(f"  quota status:  {plan.quota_message}")

    if not plan.quota_ok:
        raise typer.Exit(code=3)


@app.command()
def pull(
    spec_path: SpecArg,
    job_id: Annotated[
        str | None,
        typer.Option("--job-id", help="Specific Cloud Batch job ID (defaults to latest run)."),
    ] = None,
    include_optimizer: Annotated[
        bool,
        typer.Option("--include-optimizer", help="Also download optimizer.pt checkpoint."),
    ] = False,
) -> None:
    """Download trained .safetensors LoRA weights and sample images from GCS to local runs/."""
    spec = _load_or_exit(spec_path)
    try:
        res = pull_training_outputs(
            spec,
            job_id=job_id,
            include_optimizer=include_optimizer,
        )
    except (FileNotFoundError, RuntimeError) as exc:
        typer.secho(f"PULL FAILED: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    typer.secho(f"OUTPUTS PULLED: {res.local_output_dir}", fg=typer.colors.GREEN)
    typer.echo(f"  job_id:        {res.job_id}")
    typer.echo(f"  safetensors:   {len(res.safetensors_files)} file(s)")
    for sf in res.safetensors_files:
        size_mb = sf.stat().st_size / (1024 * 1024)
        typer.echo(f"    - {sf} ({size_mb:.1f} MB)")
    typer.echo(f"  samples:       {len(res.sample_images)} image(s)")
    typer.echo(f"  gcs console:   {res.console_url}")


@app.command()
def apply(
    spec_path: SpecArg,
    input_dir: Annotated[
        str | None,
        typer.Option(
            "--input",
            help="Local folder or gs:// URI of photos/drawings to stylize "
            "(defaults to gs://<bucket>/<prefix>/<name>/to_stylize).",
        ),
    ] = None,
    mode: Annotated[
        str,
        typer.Option(
            "--mode",
            help=(
                "Stylization mode: 'controlnet_canny' (recommended artistic transfer) or 'img2img'."
            ),
        ),
    ] = "controlnet_canny",
    strengths: Annotated[
        str | None,
        typer.Option(
            "--strengths",
            help="Comma-separated ControlNet scales (default 0.45,0.65,0.85) or img2img strengths.",
        ),
    ] = None,
    lora_scale: Annotated[
        float | None,
        typer.Option("--lora-scale", help="LoRA weight (default 1.1 ControlNet / 0.85 img2img)."),
    ] = None,
    steps: Annotated[
        int,
        typer.Option("--steps", help="Number of SDXL denoising steps."),
    ] = 30,
    guidance: Annotated[
        float | None,
        typer.Option("--guidance", help="CFG scale (default 7.0 ControlNet / 6.5 img2img)."),
    ] = None,
    prompt: Annotated[
        str | None,
        typer.Option("--prompt", help="Optional manual prompt override for all images."),
    ] = None,
    auto_prompt: Annotated[
        bool,
        typer.Option(
            "--auto-prompt/--no-auto-prompt",
            help="Use Vertex AI Gemini to auto-describe each input image subject.",
        ),
    ] = True,
    checkpoint: Annotated[
        str | None,
        typer.Option("--checkpoint", help="Optional step number (e.g. '1500') instead of final."),
    ] = None,
    lora_uri: Annotated[
        str | None,
        typer.Option("--lora-uri", help="Optional explicit gs:// URI to a .safetensors LoRA."),
    ] = None,
    project: ProjectOpt = None,
    dry_run: DryRunOpt = False,
    sync: SyncOpt = True,
    tag: TagOpt = "latest",
) -> None:
    """Apply a trained SDXL LoRA filter (ControlNet Canny or img2img) via Cloud Batch L4 Spot."""
    spec = _load_or_exit(spec_path)
    try:
        parsed_strengths = parse_strengths(strengths) if strengths else None
        plan = run_apply(
            spec,
            input_source=input_dir,
            mode=mode,
            project_id=project,
            lora_gcs_uri=lora_uri,
            checkpoint=checkpoint,
            strengths=parsed_strengths,
            lora_scale=lora_scale,
            num_inference_steps=steps,
            guidance_scale=guidance,
            prompt_override=prompt,
            auto_prompt=auto_prompt,
            dry_run=dry_run,
            sync_gcs=sync,
            image_tag=tag,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        typer.secho(f"APPLY FAILED: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    status_label = (
        "SUBMITTED" if plan.submitted else ("DRY-RUN READY" if dry_run else "BLOCKED (GPU QUOTA)")
    )
    color = typer.colors.GREEN if plan.submitted or dry_run else typer.colors.YELLOW
    typer.secho(f"APPLY {status_label}: {plan.job_id} ({plan.mode})", fg=color)
    typer.echo(f"  images:        {plan.input_count} input(s) x levels={plan.strengths}")
    typer.echo(f"  lora:          {plan.lora_gcs_uri} (scale={plan.lora_scale})")
    typer.echo(f"  region / gpu:  {plan.region} | g2-standard-8 (1x nvidia-l4, SPOT)")
    typer.echo(f"  gcs outputs:   {plan.gcs_output_uri}")
    typer.echo(f"  gcs console:   {plan.console_output_url}")
    typer.echo(f"  quota status:  {plan.quota_message}")

    if not plan.quota_ok:
        raise typer.Exit(code=3)
