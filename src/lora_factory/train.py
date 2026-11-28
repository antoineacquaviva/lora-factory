"""Stage 4 (`train`): ai-toolkit YAML generator, GCS rsync, Cloud Build, and Cloud Batch L4 Spot."""

from __future__ import annotations

import json
import os
import re
import subprocess
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from lora_factory.dataset import export_dataset
from lora_factory.schemas import BaseModelTarget, FilterSpec
from lora_factory.vertex import resolve_gcp_project

DEFAULT_AI_TOOLKIT_COMMIT = "89680b0e84a6aa0540d44b93025056b128369e54"
WORKER_IMAGE_NAME = "ai-toolkit-worker"
# Container-Optimized OS (Cloud Batch default) mounts writable volumes under /mnt/disks/
GCS_MOUNT_ROOT = "/mnt/disks/gcs"
MAX_HARD_DURATION_SECONDS = 14400
SMOKE_TEST_STEPS = 50
SMOKE_TEST_MAX_DURATION_SECONDS = 1800
SDXL_BASE_MODEL = "stabilityai/stable-diffusion-xl-base-1.0"
FLUX_BASE_MODEL = "black-forest-labs/FLUX.1-dev"


@dataclass(frozen=True)
class TrainingPlan:
    """Artifacts and identifiers produced when preparing or submitting a Cloud Batch GPU run."""

    job_id: str
    project_id: str
    region: str
    image_uri: str
    gcs_run_uri: str
    local_configs_dir: Path
    config_files: dict[BaseModelTarget, Path]
    batch_job_path: Path
    exported_pairs: int
    effective_steps: int
    max_run_duration_seconds: int
    synced_to_gcs: bool
    submitted: bool
    quota_ok: bool
    quota_message: str


def worker_image_uri(
    project_id: str,
    region: str,
    repo: str,
    tag: str = "latest",
) -> str:
    """Construct the Artifact Registry Docker image URI co-located with GPU region."""
    return f"{region}-docker.pkg.dev/{project_id}/{repo}/{WORKER_IMAGE_NAME}:{tag}"


def _default_sample_prompts(spec: FilterSpec) -> list[str]:
    if spec.training.sample_prompts:
        return list(spec.training.sample_prompts)
    return [
        f"{spec.trigger_word}, a clear central subject in balanced framing, full shot",
        f"{spec.trigger_word}, intricate close-up detail study, detail crop, close-up",
    ]


def build_ai_toolkit_config(
    spec: FilterSpec,
    target: BaseModelTarget,
    *,
    dataset_mount_path: str,
    output_mount_path: str,
    steps_override: int | None = None,
    sample_every_override: int | None = None,
) -> dict[str, Any]:
    """Generate a deterministic ostris/ai-toolkit YAML dict for SDXL bf16 or Flux.1 fp8."""
    train_cfg = spec.training
    effective_steps = steps_override if steps_override is not None else train_cfg.steps
    raw_sample_every = (
        sample_every_override if sample_every_override is not None else train_cfg.sample_every
    )
    effective_sample_every = max(1, min(raw_sample_every, effective_steps))
    save_every = max(1, min(250, effective_steps))

    run_name = f"{spec.name}_{target.value}"
    prompts = _default_sample_prompts(spec)

    if target is BaseModelTarget.SDXL:
        model_block: dict[str, Any] = {
            "name_or_path": SDXL_BASE_MODEL,
            "is_xl": True,
            "quantize": False,
        }
        train_block: dict[str, Any] = {
            "batch_size": 1,
            "steps": effective_steps,
            "gradient_accumulation_steps": 1,
            "train_unet": True,
            "train_text_encoder": False,
            "gradient_checkpointing": True,
            "noise_scheduler": "ddpm",
            "optimizer": "adamw8bit",
            "lr": train_cfg.learning_rate,
            "dtype": train_cfg.sdxl_dtype,  # bf16
            "ema_config": {"use_ema": True, "ema_decay": 0.99},
        }
        sample_block: dict[str, Any] = {
            "sampler": "euler",
            "sample_every": effective_sample_every,
            "width": 1024,
            "height": 1024,
            "prompts": prompts,
            "neg": "",
            "seed": train_cfg.seed,
            "walk_seed": True,
            "guidance_scale": 6.5,
            "sample_steps": 25,
        }
        save_dtype = train_cfg.sdxl_dtype
    else:
        # Flux.1 [dev] on 24GB NVIDIA L4: fp8 weight quantization (qfloat8) + bf16 compute
        model_block = {
            "name_or_path": FLUX_BASE_MODEL,
            "is_flux": True,
            "quantize": True,
            "qtype": "qfloat8",
        }
        train_block = {
            "batch_size": 1,
            "steps": effective_steps,
            "gradient_accumulation_steps": 1,
            "train_unet": True,
            "train_text_encoder": False,
            "gradient_checkpointing": True,
            "noise_scheduler": "flowmatch",
            "optimizer": "adamw8bit",
            "lr": train_cfg.learning_rate,
            "dtype": "bf16",
            "ema_config": {"use_ema": True, "ema_decay": 0.99},
        }
        sample_block = {
            "sampler": "flowmatch",
            "sample_every": effective_sample_every,
            "width": 1024,
            "height": 1024,
            "prompts": prompts,
            "neg": "",
            "seed": train_cfg.seed,
            "walk_seed": True,
            "guidance_scale": 4.0,
            "sample_steps": 20,
        }
        save_dtype = "bf16"

    return {
        "job": "extension",
        "config": {
            "name": run_name,
            "process": [
                {
                    "type": "sd_trainer",
                    "training_folder": output_mount_path,
                    "device": "cuda:0",
                    "trigger_word": spec.trigger_word,
                    "network": {
                        "type": "lora",
                        "linear": train_cfg.lora_rank,
                        "linear_alpha": train_cfg.lora_alpha,
                    },
                    "save": {
                        "dtype": save_dtype,
                        "save_every": save_every,
                        "max_step_saves_to_keep": 4,
                        "push_to_hub": False,
                    },
                    "datasets": [
                        {
                            "folder_path": dataset_mount_path,
                            "caption_ext": "txt",
                            "caption_dropout_rate": 0.05,
                            "shuffle_tokens": False,
                            "cache_latents": True,
                            "cache_latents_to_disk": False,
                            "resolution": [512, 768, 1024],
                        }
                    ],
                    "train": train_block,
                    "model": model_block,
                    "sample": sample_block,
                }
            ],
        },
        "meta": {
            "name": run_name,
            "version": "2.0",
            "lora_factory_mode": spec.mode.value,
            "target_architecture": target.value,
            "target_precision": (
                train_cfg.sdxl_dtype if target is BaseModelTarget.SDXL else train_cfg.flux_dtype
            ),
        },
    }


def build_batch_job_spec(
    spec: FilterSpec,
    *,
    image_uri: str,
    config_mount_paths: list[str],
    max_run_duration_override: int | None = None,
    hf_token: str | None = None,
) -> dict[str, Any]:
    """Build a FinOps-hardened Google Cloud Batch JSON job spec (g2-standard-8, L4, SPOT)."""
    train_cfg = spec.training
    if train_cfg.provisioning_model != "SPOT":
        msg = "FinOps guardrail violation: Cloud Batch provisioningModel must be SPOT."
        raise ValueError(msg)
    if train_cfg.machine_type != "g2-standard-8":
        msg = "FinOps guardrail violation: machineType must be g2-standard-8."
        raise ValueError(msg)
    if train_cfg.accelerator_type != "nvidia-l4" or train_cfg.accelerator_count != 1:
        msg = "FinOps guardrail violation: accelerator must be 1x nvidia-l4."
        raise ValueError(msg)

    duration = (
        max_run_duration_override
        if max_run_duration_override is not None
        else train_cfg.max_run_duration_seconds
    )
    if duration < 300 or duration > MAX_HARD_DURATION_SECONDS:
        msg = (
            f"FinOps guardrail violation: maxRunDuration ({duration}s) must be "
            f"between 300s and {MAX_HARD_DURATION_SECONDS}s."
        )
        raise ValueError(msg)

    if not config_mount_paths:
        msg = "At least one mounted ai-toolkit YAML config path is required."
        raise ValueError(msg)

    env_vars: dict[str, str] = {
        "SEED": str(train_cfg.seed),
        "HF_HOME": "/tmp/hf_cache",
        "HF_HUB_ENABLE_HF_TRANSFER": "1",
    }
    if hf_token:
        env_vars["HF_TOKEN"] = hf_token

    return {
        "taskGroups": [
            {
                "taskSpec": {
                    "runnables": [
                        {
                            "container": {
                                "imageUri": image_uri,
                                "entrypoint": "python",
                                "commands": ["/app/entrypoint.py", *config_mount_paths],
                            },
                            "environment": {
                                "variables": env_vars,
                            },
                        }
                    ],
                    "volumes": [
                        {
                            "gcs": {
                                "remotePath": train_cfg.gcs_bucket,
                            },
                            "mountPath": GCS_MOUNT_ROOT,
                        }
                    ],
                    "computeResource": {
                        "cpuMilli": 6000,
                        "memoryMib": 28672,
                    },
                    "maxRunDuration": f"{duration}s",
                    "maxRetryCount": 0,
                },
                "taskCount": 1,
                "parallelism": 1,
            }
        ],
        "allocationPolicy": {
            "instances": [
                {
                    "installGpuDrivers": True,
                    "policy": {
                        "machineType": "g2-standard-8",
                        "provisioningModel": "SPOT",
                        "accelerators": [
                            {
                                "type": "nvidia-l4",
                                "count": 1,
                            }
                        ],
                        "bootDisk": {
                            "type": "pd-balanced",
                            "sizeGb": 120,
                        },
                    },
                }
            ]
        },
        "logsPolicy": {
            "destination": "CLOUD_LOGGING",
        },
    }


def _run_gcloud(args: list[str], timeout: int = 180) -> tuple[int, str, str]:
    proc = subprocess.run(
        ["gcloud", "--quiet", *args],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    return proc.returncode, proc.stdout.strip(), proc.stderr.strip()


def check_gpu_quota_ready(project_id: str, region: str) -> tuple[bool, str]:
    """Verify both project global GPUS_ALL_REGIONS and regional PREEMPTIBLE_NVIDIA_L4_GPUS >= 1."""
    rc_g, out_g, err_g = _run_gcloud(
        ["compute", "project-info", "describe", "--project", project_id, "--format=json(quotas)"]
    )
    if rc_g != 0 or not out_g:
        return False, f"Unable to verify GPUS_ALL_REGIONS quota: {err_g}"

    global_avail = 0.0
    for q in json.loads(out_g).get("quotas", []):
        if q.get("metric") == "GPUS_ALL_REGIONS":
            global_avail = float(q.get("limit", 0.0)) - float(q.get("usage", 0.0))
            break
    if global_avail < 1.0:
        return (
            False,
            f"Global quota GPUS_ALL_REGIONS available={global_avail:.0f} on project {project_id}. "
            "Request GPUS_ALL_REGIONS >= 1 in GCP Console (IAM & Admin > Quotas) before launching.",
        )

    rc_r, out_r, err_r = _run_gcloud(
        [
            "compute",
            "regions",
            "describe",
            region,
            "--project",
            project_id,
            "--format=json(quotas)",
        ]
    )
    if rc_r != 0 or not out_r:
        return False, f"Unable to verify regional L4 Spot quota in {region}: {err_r}"

    reg_avail = 0.0
    for q in json.loads(out_r).get("quotas", []):
        if q.get("metric") == "PREEMPTIBLE_NVIDIA_L4_GPUS":
            reg_avail = float(q.get("limit", 0.0)) - float(q.get("usage", 0.0))
            break
    if reg_avail < 1.0:
        return (
            False,
            f"Regional quota PREEMPTIBLE_NVIDIA_L4_GPUS available={reg_avail:.0f} in {region}.",
        )
    return (
        True,
        f"Quotas OK (GPUS_ALL_REGIONS avail={global_avail:.0f}, "
        f"{region} L4 Spot avail={reg_avail:.0f})",
    )


def sync_directory_to_gcs(local_dir: Path, gcs_uri: str) -> None:
    """Synchronize a local directory directly to GCS (zero zip, zero SSH)."""
    rc, _, err = _run_gcloud(
        [
            "storage",
            "rsync",
            "--recursive",
            "--delete-unmatched-destination-objects",
            str(local_dir),
            gcs_uri,
        ],
        timeout=600,
    )
    if rc != 0:
        msg = f"GCS rsync failed ({local_dir} -> {gcs_uri}): {err}"
        raise RuntimeError(msg)


def submit_cloud_build(
    repo_root: Path,
    *,
    project_id: str | None = None,
    region: str = "europe-west4",
    repo: str = "lora-factory",
    tag: str = "latest",
) -> str:
    """Build and push the ai-toolkit worker image remotely via Google Cloud Build."""
    resolved_project = resolve_gcp_project(project_id)
    image_uri = worker_image_uri(resolved_project, region, repo, tag)
    docker_dir = repo_root / "docker"
    cloudbuild_cfg = docker_dir / "cloudbuild.yaml"
    if not cloudbuild_cfg.is_file():
        msg = f"Cloud Build config not found: {cloudbuild_cfg}"
        raise FileNotFoundError(msg)

    # Ensure Artifact Registry repository exists in target GPU region
    rc_desc, _, _ = _run_gcloud(
        [
            "artifacts",
            "repositories",
            "describe",
            repo,
            f"--location={region}",
            f"--project={resolved_project}",
        ]
    )
    if rc_desc != 0:
        rc_create, _, err_create = _run_gcloud(
            [
                "artifacts",
                "repositories",
                "create",
                repo,
                "--repository-format=docker",
                f"--location={region}",
                f"--project={resolved_project}",
                "--description=lora-factory v2 ai-toolkit GPU training workers",
            ]
        )
        if rc_create != 0:
            msg = f"Failed to create Artifact Registry repo '{repo}' in {region}: {err_create}"
            raise RuntimeError(msg)

    rc, _, err = _run_gcloud(
        [
            "builds",
            "submit",
            str(docker_dir),
            f"--project={resolved_project}",
            f"--config={cloudbuild_cfg}",
            f"--substitutions=_IMAGE_URI={image_uri}",
        ],
        timeout=2700,
    )
    if rc != 0:
        msg = f"Cloud Build failed for {image_uri}:\n{err}"
        raise RuntimeError(msg)
    return image_uri


def submit_cloud_batch_job(
    job_id: str,
    *,
    region: str,
    project_id: str,
    job_spec_path: Path,
) -> str:
    """Submit a Google Cloud Batch job spec JSON and return stdout summary."""
    rc, out, err = _run_gcloud(
        [
            "batch",
            "jobs",
            "submit",
            job_id,
            f"--project={project_id}",
            f"--location={region}",
            f"--config={job_spec_path}",
        ],
        timeout=120,
    )
    if rc != 0:
        msg = f"Cloud Batch submit failed ({job_id} @ {region}):\n{err}"
        raise RuntimeError(msg)
    return out


def _sanitize_job_id(spec_name: str, smoke_test: bool) -> str:
    slug = re.sub(r"[^a-z0-9-]+", "-", spec_name.lower()).strip("-")[:28]
    ts = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    prefix = "lf-smoke" if smoke_test else "lf-train"
    return f"{prefix}-{slug}-{ts}"


@dataclass(frozen=True)
class PullResult:
    """Summary of trained LoRA weights and sample images fetched from GCS."""

    job_id: str
    gcs_output_uri: str
    local_output_dir: Path
    safetensors_files: list[Path]
    sample_images: list[Path]
    console_url: str


def find_latest_gcs_job_id(spec: FilterSpec) -> str:
    """Return the most recent job_id directory under gs://<bucket>/<prefix>/<spec.name>/."""
    train_cfg = spec.training
    base_uri = f"gs://{train_cfg.gcs_bucket}/{train_cfg.gcs_prefix.strip('/')}/{spec.name}/"
    rc, out, err = _run_gcloud(["storage", "ls", base_uri], timeout=60)
    if rc != 0 or not out:
        msg = f"No GCS runs found under {base_uri}: {err or 'empty'}"
        raise FileNotFoundError(msg)

    job_ids = sorted(
        name
        for line in out.splitlines()
        if line.strip().endswith("/")
        and (name := line.rstrip("/").rsplit("/", 1)[-1]).startswith(("lf-train-", "lf-smoke-"))
    )
    if not job_ids:
        msg = f"No training job directories (lf-train-*/lf-smoke-*) found under {base_uri}"
        raise FileNotFoundError(msg)
    return job_ids[-1]


def pull_training_outputs(
    spec: FilterSpec,
    *,
    base_dir: Path | None = None,
    job_id: str | None = None,
    include_optimizer: bool = False,
) -> PullResult:
    """Download trained .safetensors weights and sample images from GCS into runs/<name>/outputs."""
    root = base_dir if base_dir is not None else Path.cwd()
    train_cfg = spec.training
    resolved_job_id = job_id.strip() if job_id else find_latest_gcs_job_id(spec)
    gcs_rel = f"{train_cfg.gcs_prefix.strip('/')}/{spec.name}/{resolved_job_id}/output"
    gcs_output_uri = f"gs://{train_cfg.gcs_bucket}/{gcs_rel}"
    local_output_dir = spec.run_dir(root) / "outputs" / resolved_job_id
    local_output_dir.mkdir(parents=True, exist_ok=True)

    rsync_args = ["storage", "rsync", "--recursive"]
    if not include_optimizer:
        rsync_args.extend(["--exclude", r".*optimizer\.pt$"])
    rsync_args.extend([gcs_output_uri, str(local_output_dir)])

    rc, _, err = _run_gcloud(rsync_args, timeout=600)
    if rc != 0:
        msg = f"Failed to pull outputs from {gcs_output_uri}: {err}"
        raise RuntimeError(msg)

    safetensors = sorted(local_output_dir.rglob("*.safetensors"))
    samples = sorted(
        p
        for p in local_output_dir.rglob("*")
        if p.is_file()
        and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
        and ".thumbs" not in p.parts
    )
    console_url = (
        f"https://console.cloud.google.com/storage/browser/{train_cfg.gcs_bucket}/{gcs_rel}"
    )
    return PullResult(
        job_id=resolved_job_id,
        gcs_output_uri=gcs_output_uri,
        local_output_dir=local_output_dir,
        safetensors_files=safetensors,
        sample_images=samples,
        console_url=console_url,
    )


def run_training(
    spec: FilterSpec,
    *,
    base_dir: Path | None = None,
    project_id: str | None = None,
    smoke_test: bool = False,
    dry_run: bool = False,
    sync_gcs: bool = True,
    image_tag: str = "latest",
    hf_token: str | None = None,
) -> TrainingPlan:
    """Execute Stage 4 (`train`): export dataset, generate ai-toolkit YAMLs, sync GCS, Batch."""
    root = base_dir if base_dir is not None else Path.cwd()
    run_dir = spec.run_dir(root)

    # Always refresh clean dataset pairs honoring current audit.blacklist
    export_report = export_dataset(spec, base_dir=root)

    resolved_project = (
        project_id if project_id else ("dry-run-project" if dry_run else resolve_gcp_project())
    )
    train_cfg = spec.training
    job_id = _sanitize_job_id(spec.name, smoke_test=smoke_test)
    image_uri = worker_image_uri(
        resolved_project,
        train_cfg.gcp_region,
        train_cfg.artifact_registry_repo,
        image_tag,
    )

    gcs_rel_base = f"{train_cfg.gcs_prefix.strip('/')}/{spec.name}/{job_id}"
    gcs_run_uri = f"gs://{train_cfg.gcs_bucket}/{gcs_rel_base}"
    mount_dataset_path = f"{GCS_MOUNT_ROOT}/{gcs_rel_base}/dataset"
    mount_configs_dir = f"{GCS_MOUNT_ROOT}/{gcs_rel_base}/configs"
    mount_output_path = f"{GCS_MOUNT_ROOT}/{gcs_rel_base}/output"

    effective_steps = SMOKE_TEST_STEPS if smoke_test else train_cfg.steps
    effective_sample_every = SMOKE_TEST_STEPS if smoke_test else train_cfg.sample_every
    effective_duration = (
        min(SMOKE_TEST_MAX_DURATION_SECONDS, train_cfg.max_run_duration_seconds)
        if smoke_test
        else train_cfg.max_run_duration_seconds
    )

    # In smoke_test mode, run SDXL only if both targets are configured (avoids Flux gated HF token)
    active_targets = (
        [BaseModelTarget.SDXL]
        if (smoke_test and BaseModelTarget.SDXL in train_cfg.targets)
        else list(train_cfg.targets)
    )

    resolved_hf_token = (
        hf_token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    )
    if BaseModelTarget.FLUX in active_targets and not resolved_hf_token and not dry_run:
        msg = (
            "Flux.1 [dev] requires a Hugging Face token (HF_TOKEN env var) to download gated "
            "weights. Export HF_TOKEN or train targeting `sdxl` only."
        )
        raise ValueError(msg)

    local_configs_dir = run_dir / "train_configs" / job_id
    local_configs_dir.mkdir(parents=True, exist_ok=True)

    config_files: dict[BaseModelTarget, Path] = {}
    config_mount_paths: list[str] = []
    for target in active_targets:
        cfg_dict = build_ai_toolkit_config(
            spec,
            target,
            dataset_mount_path=mount_dataset_path,
            output_mount_path=mount_output_path,
            steps_override=effective_steps,
            sample_every_override=effective_sample_every,
        )
        cfg_filename = f"ai_toolkit_{target.value}.yaml"
        cfg_path = local_configs_dir / cfg_filename
        cfg_path.write_text(yaml.safe_dump(cfg_dict, sort_keys=False), encoding="utf-8")
        config_files[target] = cfg_path
        config_mount_paths.append(f"{mount_configs_dir}/{cfg_filename}")

    batch_spec = build_batch_job_spec(
        spec,
        image_uri=image_uri,
        config_mount_paths=config_mount_paths,
        max_run_duration_override=effective_duration,
        hf_token=resolved_hf_token,
    )
    batch_job_path = local_configs_dir / "batch_job.json"
    # Never persist secret HF_TOKEN into local disk artifacts if present
    sanitized_batch_spec = json.loads(json.dumps(batch_spec))
    env_vars = sanitized_batch_spec["taskGroups"][0]["taskSpec"]["runnables"][0]["environment"][
        "variables"
    ]
    if "HF_TOKEN" in env_vars:
        env_vars["HF_TOKEN"] = "<REDACTED_FROM_ENV>"
    batch_job_path.write_text(json.dumps(sanitized_batch_spec, indent=2), encoding="utf-8")

    synced = False
    if sync_gcs and not dry_run:
        sync_directory_to_gcs(export_report.dataset_dir, f"{gcs_run_uri}/dataset")
        sync_directory_to_gcs(local_configs_dir, f"{gcs_run_uri}/configs")
        synced = True

    if dry_run:
        return TrainingPlan(
            job_id=job_id,
            project_id=resolved_project,
            region=train_cfg.gcp_region,
            image_uri=image_uri,
            gcs_run_uri=gcs_run_uri,
            local_configs_dir=local_configs_dir,
            config_files=config_files,
            batch_job_path=batch_job_path,
            exported_pairs=export_report.exported_count,
            effective_steps=effective_steps,
            max_run_duration_seconds=effective_duration,
            synced_to_gcs=synced,
            submitted=False,
            quota_ok=True,
            quota_message="Dry-run: skipped live GPU quota check and Batch submission.",
        )

    quota_ok, quota_msg = check_gpu_quota_ready(resolved_project, train_cfg.gcp_region)
    if not quota_ok:
        return TrainingPlan(
            job_id=job_id,
            project_id=resolved_project,
            region=train_cfg.gcp_region,
            image_uri=image_uri,
            gcs_run_uri=gcs_run_uri,
            local_configs_dir=local_configs_dir,
            config_files=config_files,
            batch_job_path=batch_job_path,
            exported_pairs=export_report.exported_count,
            effective_steps=effective_steps,
            max_run_duration_seconds=effective_duration,
            synced_to_gcs=synced,
            submitted=False,
            quota_ok=False,
            quota_message=quota_msg,
        )

    # Write temporary live submit spec if HF_TOKEN was provided, then clean up immediately
    submit_path = batch_job_path
    temp_secret_path: Path | None = None
    try:
        if resolved_hf_token:
            temp_secret_path = local_configs_dir / ".batch_job_live.json"
            temp_secret_path.write_text(json.dumps(batch_spec, indent=2), encoding="utf-8")
            submit_path = temp_secret_path
        submit_cloud_batch_job(
            job_id,
            region=train_cfg.gcp_region,
            project_id=resolved_project,
            job_spec_path=submit_path,
        )
    finally:
        if temp_secret_path is not None and temp_secret_path.exists():
            temp_secret_path.unlink()

    return TrainingPlan(
        job_id=job_id,
        project_id=resolved_project,
        region=train_cfg.gcp_region,
        image_uri=image_uri,
        gcs_run_uri=gcs_run_uri,
        local_configs_dir=local_configs_dir,
        config_files=config_files,
        batch_job_path=batch_job_path,
        exported_pairs=export_report.exported_count,
        effective_steps=effective_steps,
        max_run_duration_seconds=effective_duration,
        synced_to_gcs=synced,
        submitted=True,
        quota_ok=True,
        quota_message=quota_msg,
    )
