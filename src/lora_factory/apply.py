"""Cloud Batch L4 Spot img2img stylization runner reusing the ai-toolkit worker image."""

from __future__ import annotations

import json
import re
import shutil
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from PIL import Image

from lora_factory.caption import (
    ALL_SCALE_TAGS,
    filter_forbidden_terms,
    make_vertex_captioner,
    normalize_tags,
)
from lora_factory.extract import discover_raw_images, sync_gcs_raw_images
from lora_factory.schemas import BoundingBox2D, CropRecord, CropScale, FilterSpec
from lora_factory.train import (
    GCS_MOUNT_ROOT,
    MAX_HARD_DURATION_SECONDS,
    SDXL_BASE_MODEL,
    _run_gcloud,
    check_gpu_quota_ready,
    find_latest_gcs_job_id,
    submit_cloud_batch_job,
    sync_directory_to_gcs,
    worker_image_uri,
)
from lora_factory.vertex import resolve_gcp_project

DEFAULT_IMG2IMG_STRENGTHS = (0.45, 0.60, 0.75)
DEFAULT_CONTROLNET_SCALES = (0.45, 0.65, 0.85)
DEFAULT_APPLY_DURATION_SECONDS = 3600
CONTROLNET_CANNY_SDXL_MODEL = "diffusers/controlnet-canny-sdxl-1.0"
ANTI_PHOTO_NEGATIVE_PROMPT = (
    "photograph, photorealistic, photo, DSLR, camera, bokeh, depth of field, "
    "hyperrealistic, 3d render, blurry, low quality, watermark, signature, text, deformed"
)
DEFAULT_CONTROLNET_PROMPT_SUFFIX = "painted folk artwork, bold stylized illustration"
VALID_APPLY_MODES = ("controlnet_canny", "img2img")

DescriberFn = Callable[[Image.Image, CropRecord, FilterSpec], list[str]]


@dataclass(frozen=True)
class ApplyPlan:
    """Artifacts and status produced when preparing or launching a Cloud Batch stylization job."""

    job_id: str
    mode: str
    project_id: str
    region: str
    image_uri: str
    lora_gcs_uri: str
    gcs_run_uri: str
    gcs_output_uri: str
    console_output_url: str
    input_count: int
    strengths: list[float]
    lora_scale: float
    batch_job_path: Path
    synced_to_gcs: bool
    submitted: bool
    quota_ok: bool
    quota_message: str


def parse_strengths(raw: str) -> list[float]:
    """Parse a comma-separated list of img2img denoising strengths in (0.05..0.98]."""
    values: list[float] = []
    for part in raw.split(","):
        cleaned = part.strip()
        if not cleaned:
            continue
        val = float(cleaned)
        if not (0.05 <= val <= 0.98):
            msg = f"Invalid img2img strength {val}: must be between 0.05 and 0.98"
            raise ValueError(msg)
        values.append(round(val, 3))
    if not values:
        msg = "At least one strength value is required (e.g. '0.45,0.60,0.75')"
        raise ValueError(msg)
    return values


def resolve_latest_lora_gcs_uri(
    spec: FilterSpec,
    *,
    train_job_id: str | None = None,
    checkpoint: str | None = None,
) -> str:
    """Resolve the GCS URI of the trained SDXL .safetensors LoRA file."""
    train_cfg = spec.training
    resolved_job = train_job_id.strip() if train_job_id else find_latest_gcs_job_id(spec)
    model_dir_uri = (
        f"gs://{train_cfg.gcs_bucket}/{train_cfg.gcs_prefix.strip('/')}/"
        f"{spec.name}/{resolved_job}/output/{spec.name}_sdxl"
    )
    if checkpoint and checkpoint.strip():
        step_num = int(checkpoint.strip())
        filename = f"{spec.name}_sdxl_{step_num:09d}.safetensors"
    else:
        filename = f"{spec.name}_sdxl.safetensors"

    candidate_uri = f"{model_dir_uri}/{filename}"
    rc, _, err = _run_gcloud(["storage", "ls", candidate_uri], timeout=60)
    if rc != 0:
        msg = f"Trained LoRA not found on GCS at {candidate_uri}: {err}"
        raise FileNotFoundError(msg)
    return candidate_uri


def gcs_uri_to_mount_path(gcs_uri: str, expected_bucket: str) -> str:
    """Translate gs://<bucket>/<rel> to the COS GCS Fuse path /mnt/disks/gcs/<rel>."""
    prefix = f"gs://{expected_bucket}/"
    if not gcs_uri.startswith(prefix):
        msg = (
            f"GCS URI '{gcs_uri}' must live inside the mounted bucket 'gs://{expected_bucket}/' "
            "for native GCS Fuse access."
        )
        raise ValueError(msg)
    rel = gcs_uri.removeprefix(prefix).lstrip("/")
    return f"{GCS_MOUNT_ROOT}/{rel}"


def _sanitize_gcp_label(value: str) -> str:
    cleaned = re.sub(r"[^a-z0-9_-]+", "-", value.lower()).strip("-_")
    return (cleaned or "unknown")[:63]


def build_apply_batch_job_spec(
    spec: FilterSpec,
    *,
    image_uri: str,
    worker_script_mount_path: str,
    config_mount_path: str,
    max_run_duration_seconds: int = DEFAULT_APPLY_DURATION_SECONDS,
    labels: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Build a FinOps-hardened Cloud Batch L4 Spot JSON spec for batch img2img stylization."""
    train_cfg = spec.training
    if train_cfg.provisioning_model != "SPOT":
        msg = "FinOps guardrail violation: Cloud Batch provisioningModel must be SPOT."
        raise ValueError(msg)
    if max_run_duration_seconds < 300 or max_run_duration_seconds > MAX_HARD_DURATION_SECONDS:
        msg = (
            f"FinOps guardrail violation: maxRunDuration ({max_run_duration_seconds}s) "
            f"must be between 300s and {MAX_HARD_DURATION_SECONDS}s."
        )
        raise ValueError(msg)

    job_spec: dict[str, Any] = {
        "taskGroups": [
            {
                "taskSpec": {
                    "runnables": [
                        {
                            "container": {
                                "imageUri": image_uri,
                                "entrypoint": "python",
                                "commands": [worker_script_mount_path, config_mount_path],
                            },
                            "environment": {
                                "variables": {
                                    "HF_HOME": "/tmp/hf_cache",
                                    "HF_HUB_ENABLE_HF_TRANSFER": "1",
                                }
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
                    "maxRunDuration": f"{max_run_duration_seconds}s",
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
    if labels:
        job_spec["labels"] = {
            _sanitize_gcp_label(k): _sanitize_gcp_label(v) for k, v in labels.items() if k.strip()
        }
    return job_spec


def describe_pil_image_prompt(
    image: Image.Image,
    filename: str,
    spec: FilterSpec,
    describer: DescriberFn,
    *,
    mode: str = "controlnet_canny",
    style_prompt_suffix: str | None = None,
) -> str:
    """Describe an in-memory PIL image via Vertex AI captioner and format the stylization prompt."""
    w, h = image.size
    dummy_crop = CropRecord(
        crop_id=Path(filename).stem or "input",
        source_image=filename,
        scale=CropScale.FULL_SHOT,
        box_2d=BoundingBox2D(ymin=0, xmin=0, ymax=1000, xmax=1000),
        width=max(1, w),
        height=max(1, h),
        bucket_ratio="1:1",
    )
    raw_tags = describer(image, dummy_crop, spec)
    norm = normalize_tags(raw_tags, trigger_word=spec.trigger_word, max_tags=18)
    clean, _ = filter_forbidden_terms(norm, spec.captioning.forbidden_terms)
    clean_no_scale = [t for t in clean if t not in ALL_SCALE_TAGS]
    prompt_text = ", ".join([spec.trigger_word, *clean_no_scale, "full shot"])
    if mode == "controlnet_canny":
        suffix = (
            DEFAULT_CONTROLNET_PROMPT_SUFFIX
            if style_prompt_suffix is None
            else style_prompt_suffix.strip()
        )
        if suffix:
            prompt_text = f"{prompt_text}, {suffix}"
    return prompt_text


def _describe_input_image(
    img_path: Path,
    spec: FilterSpec,
    describer: DescriberFn,
) -> str:
    with Image.open(img_path) as opened:
        opened.load()
        return describe_pil_image_prompt(
            opened,
            img_path.name,
            spec,
            describer,
            mode="img2img",
        )


def _sanitize_apply_job_id(spec_name: str) -> str:
    slug = re.sub(r"[^a-z0-9-]+", "-", spec_name.lower()).strip("-")[:28]
    ts = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    return f"lf-apply-{slug}-{ts}"


def run_apply(
    spec: FilterSpec,
    *,
    input_source: str | None = None,
    mode: str = "controlnet_canny",
    base_dir: Path | None = None,
    project_id: str | None = None,
    lora_gcs_uri: str | None = None,
    train_job_id: str | None = None,
    checkpoint: str | None = None,
    strengths: list[float] | None = None,
    lora_scale: float | None = None,
    num_inference_steps: int = 30,
    guidance_scale: float | None = None,
    control_guidance_end: float = 0.85,
    prompt_override: str | None = None,
    auto_prompt: bool = True,
    dry_run: bool = False,
    sync_gcs: bool = True,
    image_tag: str = "latest",
    describer: DescriberFn | None = None,
) -> ApplyPlan:
    """Prepare and launch a Cloud Batch L4 Spot SDXL stylization job (ControlNet or img2img)."""
    if mode not in VALID_APPLY_MODES:
        msg = f"Invalid apply mode '{mode}'. Choose from: {', '.join(VALID_APPLY_MODES)}"
        raise ValueError(msg)

    root = base_dir if base_dir is not None else Path.cwd()
    run_dir = spec.run_dir(root)
    train_cfg = spec.training
    default_levels = (
        DEFAULT_CONTROLNET_SCALES if mode == "controlnet_canny" else DEFAULT_IMG2IMG_STRENGTHS
    )
    active_strengths = list(strengths) if strengths else list(default_levels)
    effective_lora_scale = (
        lora_scale if lora_scale is not None else (1.1 if mode == "controlnet_canny" else 0.85)
    )
    effective_guidance = (
        guidance_scale
        if guidance_scale is not None
        else (7.0 if mode == "controlnet_canny" else 6.5)
    )

    resolved_project = (
        project_id if project_id else ("dry-run-project" if dry_run else resolve_gcp_project())
    )
    job_id = _sanitize_apply_job_id(spec.name)
    stage_dir = run_dir / "apply_jobs" / job_id
    inputs_stage = stage_dir / "inputs"
    inputs_stage.mkdir(parents=True, exist_ok=True)

    # 1) Resolve input images (local path or gs:// folder)
    default_gcs_inbox = (
        f"gs://{train_cfg.gcs_bucket}/{train_cfg.gcs_prefix.strip('/')}/{spec.name}/to_stylize"
    )
    source_str = input_source.strip() if input_source else default_gcs_inbox
    if source_str.startswith("gs://"):
        local_inputs_dir = sync_gcs_raw_images(source_str, inputs_stage)
    else:
        src_path = Path(source_str)
        resolved_src = src_path if src_path.is_absolute() else root / src_path
        src_images = discover_raw_images(resolved_src)
        for img in src_images:
            shutil.copy2(img, inputs_stage / img.name)
        local_inputs_dir = inputs_stage

    input_images = discover_raw_images(local_inputs_dir)
    if not input_images:
        msg = f"No supported images found in '{source_str}'. Upload images first."
        raise ValueError(msg)

    # 2) Resolve trained .safetensors URI on GCS
    if lora_gcs_uri:
        resolved_lora_uri = lora_gcs_uri.strip()
    elif dry_run:
        resolved_lora_uri = (
            f"gs://{train_cfg.gcs_bucket}/{train_cfg.gcs_prefix.strip('/')}/"
            f"{spec.name}/lf-train-dryrun/output/{spec.name}_sdxl/{spec.name}_sdxl.safetensors"
        )
    else:
        resolved_lora_uri = resolve_latest_lora_gcs_uri(
            spec,
            train_job_id=train_job_id,
            checkpoint=checkpoint,
        )
    lora_mount_path = gcs_uri_to_mount_path(resolved_lora_uri, train_cfg.gcs_bucket)

    # 3) Build per-image prompts (auto Vertex AI subject description or manual override)
    active_describer: DescriberFn | None = describer
    if not prompt_override and auto_prompt and active_describer is None and not dry_run:
        active_describer = make_vertex_captioner(spec, resolved_project)

    gcs_rel_base = f"{train_cfg.gcs_prefix.strip('/')}/{spec.name}/apply/{job_id}"
    gcs_run_uri = f"gs://{train_cfg.gcs_bucket}/{gcs_rel_base}"
    gcs_output_uri = f"{gcs_run_uri}/outputs"
    console_output_url = (
        f"https://console.cloud.google.com/storage/browser/{train_cfg.gcs_bucket}/"
        f"{gcs_rel_base}/outputs"
    )
    mount_base = f"{GCS_MOUNT_ROOT}/{gcs_rel_base}"

    config_items: list[dict[str, str]] = []
    for img_path in input_images:
        if prompt_override and prompt_override.strip():
            clean_p = prompt_override.strip()
            if spec.trigger_word.lower() not in clean_p.lower():
                clean_p = f"{spec.trigger_word}, {clean_p}"
            prompt_text = clean_p
        elif auto_prompt and active_describer is not None:
            prompt_text = _describe_input_image(img_path, spec, active_describer)
        else:
            prompt_text = f"{spec.trigger_word}, full shot"

        if mode == "controlnet_canny":
            prompt_text = f"{prompt_text}, painted folk artwork, bold stylized illustration"

        config_items.append(
            {
                "filename": img_path.name,
                "input_mount_path": f"{mount_base}/inputs/{img_path.name}",
                "prompt": prompt_text,
            }
        )

    # 4) Stage worker_apply.py + apply_config.json + batch_job.json
    worker_src = Path(__file__).resolve().parent / "worker_apply.py"
    worker_dst = stage_dir / "worker_apply.py"
    shutil.copy2(worker_src, worker_dst)

    apply_cfg = {
        "spec_name": spec.name,
        "mode": mode,
        "trigger_word": spec.trigger_word,
        "base_model": SDXL_BASE_MODEL,
        "controlnet_model": CONTROLNET_CANNY_SDXL_MODEL,
        "control_guidance_end": control_guidance_end,
        "lora_mount_path": lora_mount_path,
        "output_mount_dir": f"{mount_base}/outputs",
        "lora_scale": effective_lora_scale,
        "strengths": active_strengths,
        "num_inference_steps": num_inference_steps,
        "guidance_scale": effective_guidance,
        "negative_prompt": ANTI_PHOTO_NEGATIVE_PROMPT,
        "seed": train_cfg.seed,
        "items": config_items,
    }
    config_dst = stage_dir / "apply_config.json"
    config_dst.write_text(json.dumps(apply_cfg, indent=2), encoding="utf-8")

    image_uri = worker_image_uri(
        resolved_project,
        train_cfg.gcp_region,
        train_cfg.artifact_registry_repo,
        image_tag,
    )
    duration = min(DEFAULT_APPLY_DURATION_SECONDS, train_cfg.max_run_duration_seconds)
    batch_spec = build_apply_batch_job_spec(
        spec,
        image_uri=image_uri,
        worker_script_mount_path=f"{mount_base}/worker_apply.py",
        config_mount_path=f"{mount_base}/apply_config.json",
        max_run_duration_seconds=duration,
    )
    batch_job_path = stage_dir / "batch_job.json"
    batch_job_path.write_text(json.dumps(batch_spec, indent=2), encoding="utf-8")

    synced = False
    if sync_gcs and not dry_run:
        sync_directory_to_gcs(stage_dir, gcs_run_uri)
        synced = True

    if dry_run:
        return ApplyPlan(
            job_id=job_id,
            mode=mode,
            project_id=resolved_project,
            region=train_cfg.gcp_region,
            image_uri=image_uri,
            lora_gcs_uri=resolved_lora_uri,
            gcs_run_uri=gcs_run_uri,
            gcs_output_uri=gcs_output_uri,
            console_output_url=console_output_url,
            input_count=len(input_images),
            strengths=active_strengths,
            lora_scale=effective_lora_scale,
            batch_job_path=batch_job_path,
            synced_to_gcs=synced,
            submitted=False,
            quota_ok=True,
            quota_message="Dry-run: skipped live GPU quota check and Batch submission.",
        )

    quota_ok, quota_msg = check_gpu_quota_ready(resolved_project, train_cfg.gcp_region)
    if not quota_ok:
        return ApplyPlan(
            job_id=job_id,
            mode=mode,
            project_id=resolved_project,
            region=train_cfg.gcp_region,
            image_uri=image_uri,
            lora_gcs_uri=resolved_lora_uri,
            gcs_run_uri=gcs_run_uri,
            gcs_output_uri=gcs_output_uri,
            console_output_url=console_output_url,
            input_count=len(input_images),
            strengths=active_strengths,
            lora_scale=effective_lora_scale,
            batch_job_path=batch_job_path,
            synced_to_gcs=synced,
            submitted=False,
            quota_ok=False,
            quota_message=quota_msg,
        )

    submit_cloud_batch_job(
        job_id,
        region=train_cfg.gcp_region,
        project_id=resolved_project,
        job_spec_path=batch_job_path,
    )
    return ApplyPlan(
        job_id=job_id,
        mode=mode,
        project_id=resolved_project,
        region=train_cfg.gcp_region,
        image_uri=image_uri,
        lora_gcs_uri=resolved_lora_uri,
        gcs_run_uri=gcs_run_uri,
        gcs_output_uri=gcs_output_uri,
        console_output_url=console_output_url,
        input_count=len(input_images),
        strengths=active_strengths,
        lora_scale=effective_lora_scale,
        batch_job_path=batch_job_path,
        synced_to_gcs=synced,
        submitted=True,
        quota_ok=True,
        quota_message=quota_msg,
    )
