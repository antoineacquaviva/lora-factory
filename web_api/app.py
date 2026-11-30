"""Pure-WSGI serverless Cloud Run CPU orchestrator for lora-factory GitHub Pages UI.

FinOps & Architecture invariants:
- Pure Python WSGI (zero Flask/FastAPI/Uvicorn/Starlette/http.server imports), served by gunicorn.
- Runs on CPU-only Cloud Run (scale-to-zero = $0 idle); GPU inference runs exclusively via
  Google Cloud Batch L4 SPOT (`g2-standard-8`, `1x nvidia-l4`, `maxRunDuration`, GCS Fuse).
- Vertex AI Gemini Vision auto-prompting uses `google-genai` in ADC mode (`vertexai=True`).
- Application-layer Bearer token auth + short-lived HMAC-SHA256 signed media URLs so the
  GCS bucket remains 100% private.
"""

from __future__ import annotations

import hashlib
import hmac
import io
import json
import mimetypes
import os
import re
import time
import urllib.parse
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps, UnidentifiedImageError

from lora_factory.apply import (
    ANTI_PHOTO_NEGATIVE_PROMPT,
    CONTROLNET_CANNY_SDXL_MODEL,
    DEFAULT_APPLY_DURATION_SECONDS,
    DEFAULT_CONTROLNET_PROMPT_SUFFIX,
    DEFAULT_CONTROLNET_SCALES,
    DEFAULT_IMG2IMG_STRENGTHS,
    VALID_APPLY_MODES,
    DescriberFn,
    _sanitize_apply_job_id,
    build_apply_batch_job_spec,
    describe_pil_image_prompt,
    gcs_uri_to_mount_path,
)
from lora_factory.caption import make_vertex_captioner
from lora_factory.extract import SUPPORTED_IMAGE_EXTENSIONS
from lora_factory.schemas import FilterSpec, load_spec
from lora_factory.train import GCS_MOUNT_ROOT, SDXL_BASE_MODEL, worker_image_uri
from web_api.gcp_client import GcpRestClient, GcpRestError

StartResponse = Callable[[str, list[tuple[str, str]]], Any]

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ALLOWED_ORIGINS = ("https://antoineacquaviva.github.io",)
MAX_UPLOAD_BYTES = 15 * 1024 * 1024  # 15 MiB per image
MAX_IMAGES_PER_JOB = 12
MAX_STRENGTHS_PER_JOB = 4
MEDIA_URL_TTL_SECONDS = 3600
MIN_THUMB_PX = 128
MAX_THUMB_PX = 800

SAFE_SPEC_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{1,62}$")
SAFE_JOB_RE = re.compile(r"^lf-apply-[a-z0-9-]{4,60}$")
SAFE_REL_FILE_RE = re.compile(r"^(outputs|inputs)/[A-Za-z0-9._/-]{1,200}$")
CHECKPOINT_STEP_RE = re.compile(r"_(\d{6,9})\.safetensors$")
JOB_TS_RE = re.compile(r"(\d{8})-(\d{6})$")
ACTIVE_BATCH_STATES = frozenset({"QUEUED", "SCHEDULED", "RUNNING"})
ALLOWED_GPU_REGIONS = ("europe-west4", "europe-west1")
MAX_CONCURRENT_GPUS = 1
REGION_UI_METADATA: dict[str, dict[str, str]] = {
    "europe-west4": {
        "id": "europe-west4",
        "label": "europe-west4 (Pays-Bas — 3 zones L4, défaut)",
    },
    "europe-west1": {
        "id": "europe-west1",
        "label": "europe-west1 (Belgique — 2 zones L4, secours)",
    },
}

# Isolated studio universes (tabs + watertight galleries)
STUDIO_UNIVERSES: tuple[dict[str, Any], ...] = (
    {
        "id": "amazonia",
        "title": "Amazonia Tribal",
        "subtitle": "Art tribal amazonien & art naïf brésilien",
        "accent": "sky",
        "default_mode": "controlnet_canny",
        "controlnet_prompt_suffix": DEFAULT_CONTROLNET_PROMPT_SUFFIX,
        "specs": ("amazonia_tribal", "amazonia_tribal_graphic"),
    },
    {
        "id": "dessins_animes",
        "title": "Dessins animés",
        "subtitle": "Style dessin animé & illustration — univers dédié au second filtre LoRA",
        "accent": "amber",
        "default_mode": "controlnet_canny",
        "controlnet_prompt_suffix": "2d animated illustration, stylized cartoon artwork",
        "specs": ("dessins_animes",),
    },
)

DEFAULT_CARTOON_STRENGTHS_CN = [0.30, 0.40, 0.50, 0.62]
DEFAULT_STUDIO_STRENGTHS_IMG2IMG = [0.40, 0.52, 0.65, 0.78]

# Curated display metadata & recommended defaults (4 proposals per level)
FILTER_UI_PRESETS: dict[str, dict[str, Any]] = {
    "amazonia_tribal": {
        "universe": "amazonia",
        "level": 1,
        "level_label": "Niveau 1",
        "short_level": "N1",
        "title": "Amazonia Tribal (Mixte)",
        "subtitle": "Art tribal amazonien & art naïf brésilien (peintures, textiles, motifs)",
        "default_mode": "controlnet_canny",
        "controlnet_prompt_suffix": DEFAULT_CONTROLNET_PROMPT_SUFFIX,
        "defaults": {
            "controlnet_canny": {
                "lora_scale": 1.35,
                "strengths": [0.25, 0.35, 0.45, 0.55],
                "guidance_scale": 7.0,
                "control_guidance_end": 0.85,
                "num_inference_steps": 30,
                "canny_low_threshold": 80,
                "canny_high_threshold": 180,
            },
            "img2img": {
                "lora_scale": 0.85,
                "strengths": list(DEFAULT_STUDIO_STRENGTHS_IMG2IMG),
                "guidance_scale": 6.5,
                "num_inference_steps": 30,
            },
        },
    },
    "amazonia_tribal_graphic": {
        "universe": "amazonia",
        "level": 2,
        "level_label": "Niveau 2",
        "short_level": "N2",
        "title": "Amazonia Tribal Graphic 2D",
        "subtitle": "2D graphique pur (Chico da Silva, aplats colorés, motifs & pointillés)",
        "default_mode": "controlnet_canny",
        "controlnet_prompt_suffix": DEFAULT_CONTROLNET_PROMPT_SUFFIX,
        "defaults": {
            "controlnet_canny": {
                "lora_scale": 1.15,
                "strengths": [0.30, 0.40, 0.50, 0.62],
                "guidance_scale": 7.0,
                "control_guidance_end": 0.85,
                "num_inference_steps": 30,
                "canny_low_threshold": 80,
                "canny_high_threshold": 180,
            },
            "img2img": {
                "lora_scale": 0.85,
                "strengths": list(DEFAULT_STUDIO_STRENGTHS_IMG2IMG),
                "guidance_scale": 6.5,
                "num_inference_steps": 30,
            },
        },
    },
    "dessins_animes": {
        "universe": "dessins_animes",
        "level": 1,
        "level_label": "Niveau 1",
        "short_level": "DA1",
        "title": "Dessins animés",
        "subtitle": "Style dessin animé 2D (4 propositions : très libre → fidèle)",
        "default_mode": "controlnet_canny",
        "controlnet_prompt_suffix": "2d animated illustration, stylized cartoon artwork",
        "defaults": {
            "controlnet_canny": {
                "lora_scale": 1.15,
                "strengths": list(DEFAULT_CARTOON_STRENGTHS_CN),
                "guidance_scale": 7.0,
                "control_guidance_end": 0.85,
                "num_inference_steps": 30,
                "canny_low_threshold": 80,
                "canny_high_threshold": 180,
            },
            "img2img": {
                "lora_scale": 0.85,
                "strengths": list(DEFAULT_STUDIO_STRENGTHS_IMG2IMG),
                "guidance_scale": 6.5,
                "num_inference_steps": 30,
            },
        },
    },
}


def _resolve_universe_id(spec_name: str) -> str:
    preset = FILTER_UI_PRESETS.get(spec_name)
    if preset and preset.get("universe"):
        return str(preset["universe"])
    lower = spec_name.lower()
    for uni in STUDIO_UNIVERSES:
        uid = str(uni["id"])
        if spec_name in uni.get("specs", ()) or lower == uid or lower.startswith(f"{uid}_"):
            return uid
    return str(STUDIO_UNIVERSES[0]["id"])


def _get_universe_def(universe_id: str) -> dict[str, Any]:
    for uni in STUDIO_UNIVERSES:
        if uni["id"] == universe_id:
            return uni
    return {
        "id": universe_id,
        "title": universe_id.replace("_", " ").title(),
        "subtitle": f"Univers {universe_id}",
        "accent": "sky",
        "default_mode": "controlnet_canny",
        "controlnet_prompt_suffix": "bold 2d stylized illustration",
        "specs": (),
    }


def _original_visibility_id(universe_id: str, orig_key: str) -> str:
    return f"original:{universe_id}:{orig_key}"


def _is_original_hidden(universe_id: str, orig_key: str, hidden_ids: set[str]) -> bool:
    if _original_visibility_id(universe_id, orig_key) in hidden_ids:
        return True
    # Preserve pre-multi-universe hidden originals for the initial Amazonia gallery only
    return universe_id == "amazonia" and f"original:{orig_key}" in hidden_ids


def _default_filter_ui_meta(spec: FilterSpec) -> dict[str, Any]:
    preset = FILTER_UI_PRESETS.get(spec.name)
    if preset is not None:
        return preset
    universe_id = _resolve_universe_id(spec.name)
    uni_def = _get_universe_def(universe_id)
    cn_strengths = list(DEFAULT_CARTOON_STRENGTHS_CN) or list(DEFAULT_CONTROLNET_SCALES)
    img_strengths = list(DEFAULT_STUDIO_STRENGTHS_IMG2IMG) or list(DEFAULT_IMG2IMG_STRENGTHS)
    return {
        "universe": universe_id,
        "level": 1 if universe_id != "amazonia" else 99,
        "level_label": "Niveau 1" if universe_id != "amazonia" else "Filtre",
        "short_level": "N1" if universe_id != "amazonia" else spec.name[:8],
        "title": spec.name.replace("_", " ").title(),
        "subtitle": spec.description or f"Filtre LoRA ({spec.trigger_word})",
        "default_mode": str(uni_def.get("default_mode") or "controlnet_canny"),
        "controlnet_prompt_suffix": str(
            uni_def.get("controlnet_prompt_suffix") or "bold 2d stylized illustration"
        ),
        "defaults": {
            "controlnet_canny": {
                "lora_scale": 1.15,
                "strengths": cn_strengths,
                "guidance_scale": 7.0,
                "control_guidance_end": 0.85,
                "num_inference_steps": 30,
                "canny_low_threshold": 80,
                "canny_high_threshold": 180,
            },
            "img2img": {
                "lora_scale": 0.85,
                "strengths": img_strengths,
                "guidance_scale": 6.5,
                "num_inference_steps": 30,
            },
        },
    }


def sanitize_upload_filename(raw_name: str) -> str:
    """Sanitize a user-provided image filename into a safe ASCII basename."""
    base = Path(raw_name.replace("\\", "/")).name.strip()
    if not base:
        return "image.png"
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(base).stem).strip("._-")
    if not stem:
        stem = "image"
    ext = Path(base).suffix.lower()
    if ext not in SUPPORTED_IMAGE_EXTENSIONS:
        ext = ".png"
    return f"{stem[:80]}{ext}"


def _sanitize_download_name(raw_name: str, fallback: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(raw_name).name).strip("._-")
    return cleaned[:120] if cleaned else fallback


def _parse_job_timestamp_iso(job_id: str) -> str:
    match = JOB_TS_RE.search(job_id)
    if not match:
        return ""
    try:
        dt = datetime.strptime(f"{match.group(1)}{match.group(2)}", "%Y%m%d%H%M%S").replace(
            tzinfo=UTC
        )
        return dt.isoformat().replace("+00:00", "Z")
    except ValueError:
        return ""


def _parse_allowed_origins(raw: str | None) -> tuple[str, ...]:
    if not raw or not raw.strip():
        return DEFAULT_ALLOWED_ORIGINS
    parts = [p.strip().rstrip("/") for p in raw.split(",") if p.strip()]
    return tuple(parts) if parts else DEFAULT_ALLOWED_ORIGINS


def _sign_media_token(
    secret: str,
    spec_name: str,
    job_id: str,
    rel_file: str,
    expires_at: int,
) -> str:
    msg = f"{spec_name}|{job_id}|{rel_file}|{expires_at}".encode()
    return hmac.new(secret.encode("utf-8"), msg, hashlib.sha256).hexdigest()


def _verify_media_token(
    secret: str,
    spec_name: str,
    job_id: str,
    rel_file: str,
    expires_at: int,
    signature: str,
    *,
    now: float | None = None,
) -> bool:
    current = time.time() if now is None else now
    if expires_at < int(current):
        return False
    expected = _sign_media_token(secret, spec_name, job_id, rel_file, expires_at)
    return hmac.compare_digest(expected, signature)


def _extract_rel_from_mount(mount_path: str, prefix: str, spec_name: str, job_id: str) -> str:
    expected_root = f"{GCS_MOUNT_ROOT}/{prefix.strip('/')}/{spec_name}/apply/{job_id}/"
    if mount_path.startswith(expected_root):
        return mount_path.removeprefix(expected_root).lstrip("/")
    marker = f"/apply/{job_id}/"
    if marker in mount_path:
        return mount_path.split(marker, 1)[1].lstrip("/")
    return f"outputs/{Path(mount_path).name}"


def _infer_spec_from_batch_job(job: dict[str, Any]) -> str | None:
    labels = job.get("labels") or {}
    if isinstance(labels, dict) and labels.get("filter"):
        return str(labels["filter"])

    try:
        commands = job["taskGroups"][0]["taskSpec"]["runnables"][0]["container"]["commands"]
    except (KeyError, IndexError, TypeError):
        commands = []
    for cmd in commands:
        match = re.search(r"/([^/]+)/apply/(lf-apply-[^/]+)/", str(cmd))
        if match:
            return match.group(1)
    return None


def _extract_region_from_batch_job(job: dict[str, Any], default: str = "europe-west4") -> str:
    full_name = str(job.get("name", ""))
    match = re.search(r"/locations/([^/]+)/jobs/", full_name)
    if match:
        return match.group(1)
    labels = job.get("labels") or {}
    if isinstance(labels, dict) and labels.get("region"):
        return str(labels["region"])
    return default


def _fallback_region_for(region: str) -> str | None:
    for candidate in ALLOWED_GPU_REGIONS:
        if candidate != region:
            return candidate
    return None


def _diagnose_batch_status(
    state: str,
    events: list[dict[str, Any]],
    *,
    region: str,
    other_active_jobs: list[dict[str, Any]] | None = None,
    current_create_time: str | None = None,
) -> dict[str, Any]:
    """Translate raw Cloud Batch state & statusEvents into clear, actionable French UX metadata."""
    fallback = _fallback_region_for(region)
    op_events = [
        str(ev.get("description") or "").strip()
        for ev in events
        if str(ev.get("type") or "").upper() == "OPERATIONAL_INFO"
        and str(ev.get("description") or "").strip()
    ]
    last_op_desc = op_events[-1] if op_events else None
    last_desc = (
        str(events[-1].get("description") or "").strip()
        if events and events[-1].get("description")
        else None
    )

    if state == "SUCCEEDED":
        return {
            "code": "succeeded",
            "severity": "ok",
            "badge_label": "Terminé",
            "summary": "Traitement terminé avec succès.",
            "hint": "",
            "raw_detail": None,
            "can_cancel": False,
            "can_retry": False,
            "suggest_fallback_region": None,
        }

    if state in ("DELETION_IN_PROGRESS", "CANCELLED"):
        return {
            "code": "cancelling",
            "severity": "warn",
            "badge_label": "Annulation en cours...",
            "summary": "Annulation du lot demandée sur Cloud Batch.",
            "hint": "La VM GPU (si active) est arrêtée automatiquement.",
            "raw_detail": last_op_desc,
            "can_cancel": False,
            "can_retry": True,
            "suggest_fallback_region": None,
        }

    if state == "FAILED":
        upper_last = (last_desc or "").upper()
        if "PREEMPT" in upper_last:
            summary = "La VM GPU Spot a été interrompue par Google Cloud avant la fin du lot."
            hint = (
                "Les images déjà générées sont conservées dans ta galerie. "
                "Clique sur « Relancer » sans ré-uploader les images."
            )
        else:
            summary = "Le traitement GPU a échoué."
            hint = "Tu peux relancer ce lot en 1 clic sans ré-uploader tes images."
        return {
            "code": "failed",
            "severity": "err",
            "badge_label": "Échec",
            "summary": summary,
            "hint": hint,
            "raw_detail": last_desc,
            "can_cancel": False,
            "can_retry": True,
            "suggest_fallback_region": fallback,
        }

    if state == "RUNNING":
        return {
            "code": "running",
            "severity": "info",
            "badge_label": "Stylisation GPU en cours...",
            "summary": f"GPU L4 Spot actif ({region}) — génération des rendus en cours...",
            "hint": "Les images apparaissent au fil de l'eau dans ta galerie ci-dessous.",
            "raw_detail": None,
            "can_cancel": True,
            "can_retry": False,
            "suggest_fallback_region": None,
        }

    # QUEUED or SCHEDULED
    others = other_active_jobs or []
    running_others = [j for j in others if j.get("state") == "RUNNING"]
    earlier_others = [
        j
        for j in others
        if j.get("state") in ("QUEUED", "SCHEDULED")
        and j.get("create_time")
        and current_create_time
        and str(j["create_time"]) < str(current_create_time)
    ]
    blockers = running_others or earlier_others

    if blockers:
        blocker = blockers[0]
        blocker_title = str(
            blocker.get("filter_title") or blocker.get("job_id") or "un autre traitement"
        )
        return {
            "code": "waiting_quota",
            "severity": "warn",
            "badge_label": "En attente du GPU (1/1)",
            "summary": (
                f"En attente : « {blocker_title} » utilise déjà l'unique GPU L4 autorisé "
                f"(quota projet : {MAX_CONCURRENT_GPUS}/{MAX_CONCURRENT_GPUS})."
            ),
            "hint": (
                "Inutile de relancer : ce lot démarrera automatiquement dès la fin du lot en cours."
            ),
            "raw_detail": last_op_desc,
            "can_cancel": True,
            "can_retry": False,
            "suggest_fallback_region": None,
        }

    op_upper = (last_op_desc or "").upper()
    is_stockout = any(
        needle in op_upper
        for needle in (
            "RESOURCE_POOL_EXHAUSTED",
            "DOES NOT HAVE ENOUGH RESOURCES",
            "STOCKOUT",
        )
    )
    is_quota = any(
        needle in op_upper
        for needle in (
            "QUOTA_EXCEEDED",
            "PREEMPTIBLE_NVIDIA_L4_GPUS",
            "GPUS_ALL_REGIONS",
        )
    )

    if is_stockout:
        hint = (
            f"Tu peux patienter quelques minutes ou basculer en 1 clic vers {fallback} "
            "(région de secours) sans ré-uploader tes images."
            if fallback
            else "Google Cloud réessaie automatiquement dans les zones disponibles."
        )
        return {
            "code": "waiting_spot_capacity",
            "severity": "warn",
            "badge_label": "Attente stock GPU Spot...",
            "summary": (
                f"Pénurie temporaire de GPU L4 Spot en {region} — Google Cloud réessaie "
                "automatiquement (ce n'est pas un échec)."
            ),
            "hint": hint,
            "raw_detail": last_op_desc,
            "can_cancel": True,
            "can_retry": True,
            "suggest_fallback_region": fallback,
        }

    if is_quota:
        return {
            "code": "waiting_quota",
            "severity": "warn",
            "badge_label": "Attente libération GPU...",
            "summary": (
                "Le quota GPU L4 Spot (1/1) est en cours de libération par la VM précédente."
            ),
            "hint": (
                "Google Cloud réessaie automatiquement d'ici quelques minutes. "
                "Tu peux aussi cliquer sur « Relancer » pour forcer un essai immédiat."
            ),
            "raw_detail": last_op_desc,
            "can_cancel": True,
            "can_retry": True,
            "suggest_fallback_region": None,
        }

    if state == "QUEUED":
        return {
            "code": "queued",
            "severity": "info",
            "badge_label": "En file d'attente",
            "summary": f"Lot soumis sur Cloud Batch ({region})...",
            "hint": "Allocation d'une VM GPU L4 Spot imminente.",
            "raw_detail": last_op_desc,
            "can_cancel": True,
            "can_retry": False,
            "suggest_fallback_region": None,
        }

    return {
        "code": "provisioning",
        "severity": "warn",
        "badge_label": "Démarrage VM GPU L4 Spot...",
        "summary": f"Démarrage de la VM GPU L4 Spot en {region} (~2–3 min)...",
        "hint": "Les images apparaîtront automatiquement dans ta galerie dès qu'elles sont prêtes.",
        "raw_detail": last_op_desc,
        "can_cancel": True,
        "can_retry": False,
        "suggest_fallback_region": None,
    }


def _build_variant_download_name(
    source_filename: str,
    short_level: str,
    output_filename: str,
    job_id: str,
) -> str:
    """Create a descriptive, collision-free PNG filename for single and ZIP downloads."""
    out_path = Path(output_filename)
    ext = out_path.suffix.lower() or ".png"
    src_stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(source_filename).stem).strip("._-") or "image"
    # Extract suffix tag like cn035 or s060 from worker output name
    tag_match = re.search(r"__((?:cn|s)\d{3})$", out_path.stem)
    tag = tag_match.group(1) if tag_match else out_path.stem[-12:]
    ts_match = JOB_TS_RE.search(job_id)
    ts_short = ts_match.group(2) if ts_match else job_id[-6:]
    lvl_slug = re.sub(r"[^A-Za-z0-9]+", "", short_level) or "F"
    return f"{src_stem[:55]}__{lvl_slug}_{tag}_{ts_short}{ext}"


def _make_jpeg_thumbnail(raw_bytes: bytes, max_px: int) -> bytes:
    """Resize image bytes to a lightweight JPEG thumbnail for fast gallery loading."""
    with Image.open(io.BytesIO(raw_bytes)) as opened:
        rgb = ImageOps.exif_transpose(opened).convert("RGB")
        rgb.thumbnail((max_px, max_px), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=84, optimize=True)
    return buf.getvalue()


def _discover_checkpoints_for_spec(
    gcp: GcpRestClient,
    spec: FilterSpec,
) -> list[dict[str, Any]]:
    """List trained SDXL .safetensors checkpoints in GCS sorted newest-first, final first."""
    train_cfg = spec.training
    prefix = f"{train_cfg.gcs_prefix.strip('/')}/{spec.name}/"
    objects = gcp.gcs_list_objects(train_cfg.gcs_bucket, prefix)
    found: list[dict[str, Any]] = []
    pattern = re.compile(
        rf"^{re.escape(prefix)}(lf-(?:train|smoke)-[^/]+)/output/"
        rf"{re.escape(spec.name)}_sdxl/([^/]+\.safetensors)$"
    )
    for obj in objects:
        name = str(obj.get("name", ""))
        match = pattern.match(name)
        if not match:
            continue
        job_id, filename = match.group(1), match.group(2)
        step_match = CHECKPOINT_STEP_RE.search(filename)
        is_final = step_match is None
        step_num = int(step_match.group(1)) if step_match else None
        label = "Final" if is_final else f"Étape {step_num}"
        found.append(
            {
                "job_id": job_id,
                "filename": filename,
                "label": f"{label} ({job_id[-15:]})",
                "short_label": label,
                "is_final": is_final,
                "step": step_num,
                "size_bytes": int(obj.get("size", 0) or 0),
                "gcs_uri": f"gs://{train_cfg.gcs_bucket}/{name}",
            }
        )

    found.sort(
        key=lambda item: (
            str(item["job_id"]),
            1 if item["is_final"] else 0,
            int(item["step"] or 0),
        ),
        reverse=True,
    )
    return found


class LoraStudioApp:
    """WSGI application orchestrating the GitHub Pages UI -> GCS -> Cloud Batch L4 Spot."""

    def __init__(
        self,
        *,
        specs_dir: Path | None = None,
        gcp: GcpRestClient | None = None,
        access_token: str | None = None,
        allowed_origins: tuple[str, ...] | None = None,
        image_tag: str | None = None,
        describer_factory: Callable[[FilterSpec, str], DescriberFn] | None = None,
    ) -> None:
        self.specs_dir = specs_dir if specs_dir is not None else REPO_ROOT / "specs"
        self.gcp = (
            gcp
            if gcp is not None
            else GcpRestClient(
                project_id=os.environ.get("GCP_PROJECT_ID")
                or os.environ.get("GOOGLE_CLOUD_PROJECT")
            )
        )
        self.access_token = (
            access_token
            if access_token is not None
            else os.environ.get("APP_ACCESS_TOKEN", "").strip()
        )
        self.allowed_origins = (
            allowed_origins
            if allowed_origins is not None
            else _parse_allowed_origins(os.environ.get("ALLOWED_ORIGINS"))
        )
        self.image_tag = image_tag or os.environ.get("WORKER_IMAGE_TAG", "latest")
        self.describer_factory = describer_factory or make_vertex_captioner
        self.worker_script_path = REPO_ROOT / "src" / "lora_factory" / "worker_apply.py"
        self._specs_cache = self._load_all_specs()

    def _load_all_specs(self) -> dict[str, FilterSpec]:
        loaded: dict[str, FilterSpec] = {}
        if not self.specs_dir.is_dir():
            return loaded
        for yaml_path in sorted(self.specs_dir.glob("*.yaml")):
            try:
                spec = load_spec(yaml_path)
            except Exception:  # noqa: BLE001
                continue
            loaded[spec.name] = spec
        return loaded

    def _default_region(self) -> str:
        for spec in self._specs_cache.values():
            return spec.training.gcp_region
        return os.environ.get("GCP_REGION", "europe-west4")

    def _candidate_regions(self, preferred: str | None = None) -> list[str]:
        ordered: list[str] = []
        for reg in (preferred, self._default_region(), *ALLOWED_GPU_REGIONS):
            if reg and reg in ALLOWED_GPU_REGIONS and reg not in ordered:
                ordered.append(reg)
        return ordered or list(ALLOWED_GPU_REGIONS)

    def _list_batch_jobs_all_regions(self, *, page_size: int = 20) -> list[dict[str, Any]]:
        regions = self._candidate_regions()
        all_jobs: list[dict[str, Any]] = []
        errors: list[Exception] = []

        def _fetch(reg: str) -> list[dict[str, Any]]:
            return self.gcp.batch_list_jobs(reg, page_size=page_size)

        with ThreadPoolExecutor(max_workers=len(regions)) as pool:
            futures = [(reg, pool.submit(_fetch, reg)) for reg in regions]
            for _, fut in futures:
                try:
                    all_jobs.extend(fut.result())
                except Exception as exc:  # noqa: BLE001
                    errors.append(exc)

        if not all_jobs and len(errors) == len(regions):
            raise errors[0]

        all_jobs.sort(key=lambda j: str(j.get("createTime", "")), reverse=True)
        return all_jobs

    def _get_batch_job_with_region(
        self,
        job_id: str,
        *,
        preferred_region: str | None = None,
    ) -> tuple[dict[str, Any] | None, str]:
        regions = self._candidate_regions(preferred_region)
        for reg in regions:
            found = self.gcp.batch_get_job(reg, job_id)
            if found is not None:
                return found, _extract_region_from_batch_job(found, reg)
        return None, regions[0]

    def _extract_active_apply_jobs(
        self, raw_batch_jobs: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """Extract active lf-apply-* jobs across regions with enriched diagnosis."""
        active_raw: list[dict[str, Any]] = []
        default_reg = self._default_region()
        for job in raw_batch_jobs:
            full_name = str(job.get("name", ""))
            jid = full_name.rsplit("/", 1)[-1]
            if not jid.startswith("lf-apply-"):
                continue
            status = job.get("status") or {}
            st = str(status.get("state", "UNKNOWN"))
            if st not in ACTIVE_BATCH_STATES:
                continue
            sp_name = _infer_spec_from_batch_job(job)
            if not sp_name or sp_name not in self._specs_cache:
                continue
            ui_meta = _default_filter_ui_meta(self._specs_cache[sp_name])
            uni_id = str(ui_meta["universe"])
            uni_def = _get_universe_def(uni_id)
            reg = _extract_region_from_batch_job(job, default_reg)
            events = [
                {
                    "time": ev.get("eventTime"),
                    "type": ev.get("type"),
                    "description": ev.get("description"),
                }
                for ev in (status.get("statusEvents") or [])
            ]
            active_raw.append(
                {
                    "job_id": jid,
                    "spec_name": sp_name,
                    "universe": uni_id,
                    "universe_title": uni_def["title"],
                    "filter_title": f"{ui_meta['level_label']} — {ui_meta['title']}",
                    "state": st,
                    "region": reg,
                    "create_time": job.get("createTime"),
                    "events": events,
                }
            )

        # Sort RUNNING first, then oldest QUEUED/SCHEDULED first (natural queue order)
        active_raw.sort(
            key=lambda j: (0 if j["state"] == "RUNNING" else 1, str(j.get("create_time") or ""))
        )

        enriched: list[dict[str, Any]] = []
        for item in active_raw:
            others = [o for o in active_raw if o["job_id"] != item["job_id"]]
            status_info = _diagnose_batch_status(
                str(item["state"]),
                item["events"],
                region=str(item["region"]),
                other_active_jobs=others,
                current_create_time=item.get("create_time"),
            )
            enriched.append(
                {
                    "job_id": item["job_id"],
                    "spec_name": item["spec_name"],
                    "universe": item["universe"],
                    "universe_title": item["universe_title"],
                    "filter_title": item["filter_title"],
                    "state": item["state"],
                    "region": item["region"],
                    "create_time": item["create_time"],
                    "status_info": status_info,
                }
            )
        return enriched

    def _studio_bucket_and_prefix(self) -> tuple[str, str]:
        for spec in self._specs_cache.values():
            return spec.training.gcs_bucket, spec.training.gcs_prefix.strip("/")
        return "amazonia-sim-runs", "lora-factory"

    def _hidden_state_object(self) -> tuple[str, str]:
        bucket, prefix = self._studio_bucket_and_prefix()
        return bucket, f"{prefix}/_studio/hidden.json"

    def _load_hidden_ids(self) -> set[str]:
        bucket, obj_name = self._hidden_state_object()
        data = self.gcp.gcs_download_json(bucket, obj_name)
        if not data or not isinstance(data.get("hidden_ids"), list):
            return set()
        return {str(x).strip() for x in data["hidden_ids"] if str(x).strip()}

    def _save_hidden_ids(self, hidden_ids: set[str]) -> list[str]:
        bucket, obj_name = self._hidden_state_object()
        ordered = sorted(hidden_ids)
        payload = {"hidden_ids": ordered, "updated_at": datetime.now(UTC).isoformat()}
        self.gcp.gcs_upload_bytes(
            bucket,
            obj_name,
            json.dumps(payload, indent=2).encode("utf-8"),
            content_type="application/json",
        )
        return ordered

    # ------------------------------------------------------------------
    # HTTP & Security Helpers
    # ------------------------------------------------------------------

    def _cors_headers(self, environ: dict[str, Any]) -> list[tuple[str, str]]:
        origin = str(environ.get("HTTP_ORIGIN", "")).strip().rstrip("/")
        headers: list[tuple[str, str]] = [
            ("X-Content-Type-Options", "nosniff"),
            ("Referrer-Policy", "no-referrer"),
            ("Vary", "Origin"),
        ]
        if origin and origin in self.allowed_origins:
            headers.extend(
                [
                    ("Access-Control-Allow-Origin", origin),
                    ("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS"),
                    ("Access-Control-Allow-Headers", "Authorization, Content-Type"),
                    ("Access-Control-Max-Age", "3600"),
                ]
            )
        return headers

    def _json_response(
        self,
        environ: dict[str, Any],
        start_response: StartResponse,
        status: str,
        payload: dict[str, Any],
    ) -> Iterable[bytes]:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = [
            ("Content-Type", "application/json; charset=utf-8"),
            ("Content-Length", str(len(body))),
            ("Cache-Control", "no-store"),
            *self._cors_headers(environ),
        ]
        start_response(status, headers)
        return [body]

    def _is_authorized(self, environ: dict[str, Any]) -> bool:
        if not self.access_token:
            return False
        auth_header = str(environ.get("HTTP_AUTHORIZATION", "")).strip()
        if not auth_header.startswith("Bearer "):
            return False
        provided = auth_header.removeprefix("Bearer ").strip()
        return bool(provided) and hmac.compare_digest(provided, self.access_token)

    def _read_body(self, environ: dict[str, Any], *, max_bytes: int) -> bytes:
        raw_len = str(environ.get("CONTENT_LENGTH", "")).strip()
        stream = environ["wsgi.input"]
        if raw_len.isdigit():
            length = int(raw_len)
            if length > max_bytes:
                raise ValueError(f"Payload too large ({length} bytes > limit {max_bytes} bytes)")
            return stream.read(length)
        data = stream.read(max_bytes + 1)
        if len(data) > max_bytes:
            raise ValueError(f"Payload exceeds maximum allowed size ({max_bytes} bytes)")
        return data

    def _read_json_body(
        self, environ: dict[str, Any], *, max_bytes: int = 256 * 1024
    ) -> dict[str, Any]:
        raw = self._read_body(environ, max_bytes=max_bytes)
        if not raw:
            return {}
        parsed = json.loads(raw.decode("utf-8"))
        if not isinstance(parsed, dict):
            raise ValueError("JSON body must be an object")
        return parsed

    def _base_url(self, environ: dict[str, Any]) -> str:
        proto = str(
            environ.get("HTTP_X_FORWARDED_PROTO") or environ.get("wsgi.url_scheme") or "https"
        )
        host = str(environ.get("HTTP_X_FORWARDED_HOST") or environ.get("HTTP_HOST") or "").strip()
        if not host:
            return ""
        return f"{proto}://{host}"

    def _build_signed_media_url(
        self,
        environ: dict[str, Any],
        spec_name: str,
        job_id: str,
        rel_file: str,
        *,
        download: bool = False,
        thumb: int | None = None,
        dl_name: str | None = None,
    ) -> str:
        exp = int(time.time()) + MEDIA_URL_TTL_SECONDS
        sig = _sign_media_token(self.access_token, spec_name, job_id, rel_file, exp)
        query: dict[str, str] = {
            "spec": spec_name,
            "job": job_id,
            "file": rel_file,
            "exp": str(exp),
            "sig": sig,
        }
        if download:
            query["download"] = "1"
        if thumb is not None:
            query["thumb"] = str(max(MIN_THUMB_PX, min(MAX_THUMB_PX, int(thumb))))
        if dl_name:
            query["dl_name"] = _sanitize_download_name(dl_name, Path(rel_file).name)
        base = self._base_url(environ)
        return f"{base}/api/media?{urllib.parse.urlencode(query)}"

    # ------------------------------------------------------------------
    # Route Handlers
    # ------------------------------------------------------------------

    def _declared_universe_ids(self) -> list[str]:
        ordered = [str(u["id"]) for u in STUDIO_UNIVERSES]
        for spec_name in self._specs_cache:
            uid = _resolve_universe_id(spec_name)
            if uid not in ordered:
                ordered.append(uid)
        return ordered

    def _handle_filters(
        self, environ: dict[str, Any], start_response: StartResponse
    ) -> Iterable[bytes]:
        filters_out: list[dict[str, Any]] = []
        for spec in self._specs_cache.values():
            checkpoints = _discover_checkpoints_for_spec(self.gcp, spec)
            if not checkpoints:
                continue
            ui_meta = _default_filter_ui_meta(spec)
            uni_id = str(ui_meta["universe"])
            uni_def = _get_universe_def(uni_id)
            default_mode = str(ui_meta.get("default_mode") or "controlnet_canny")
            default_strengths = list(
                (ui_meta.get("defaults") or {}).get(default_mode, {}).get("strengths") or []
            )
            filters_out.append(
                {
                    "name": spec.name,
                    "universe": uni_id,
                    "universe_title": uni_def["title"],
                    "level": ui_meta["level"],
                    "level_label": ui_meta["level_label"],
                    "short_level": ui_meta["short_level"],
                    "title": ui_meta["title"],
                    "subtitle": ui_meta["subtitle"],
                    "description": spec.description,
                    "trigger_word": spec.trigger_word,
                    "mode": spec.mode.value,
                    "default_mode": default_mode,
                    "proposals_count": len(default_strengths),
                    "gcp_region": spec.training.gcp_region,
                    "default_lora_uri": checkpoints[0]["gcs_uri"],
                    "checkpoints": checkpoints,
                    "defaults": ui_meta["defaults"],
                    "default_negative_prompt": ANTI_PHOTO_NEGATIVE_PROMPT,
                }
            )

        filters_out.sort(key=lambda f: (str(f["universe"]), int(f["level"]), str(f["name"])))
        universes_out: list[dict[str, Any]] = []
        for uid in self._declared_universe_ids():
            uni_def = _get_universe_def(uid)
            uni_filters = [f for f in filters_out if f["universe"] == uid]
            uni_filters.sort(key=lambda f: (int(f["level"]), str(f["name"])))
            universes_out.append(
                {
                    "id": uid,
                    "title": uni_def["title"],
                    "subtitle": uni_def["subtitle"],
                    "accent": uni_def.get("accent", "sky"),
                    "ready": len(uni_filters) > 0,
                    "filters": uni_filters,
                }
            )

        default_reg = self._default_region()
        available_regions = [
            {
                "id": reg_id,
                "label": REGION_UI_METADATA.get(reg_id, {"label": reg_id})["label"],
                "is_default": reg_id == default_reg,
            }
            for reg_id in self._candidate_regions(default_reg)
        ]
        return self._json_response(
            environ,
            start_response,
            "200 OK",
            {
                "project_id": self.gcp.project_id,
                "region": default_reg,
                "available_regions": available_regions,
                "max_concurrent_gpus": MAX_CONCURRENT_GPUS,
                "max_images_per_job": MAX_IMAGES_PER_JOB,
                "max_upload_mb": MAX_UPLOAD_BYTES // (1024 * 1024),
                "universes": universes_out,
                "filters": filters_out,
            },
        )

    @staticmethod
    def _compute_gallery_stats(originals_list: list[dict[str, Any]]) -> dict[str, int]:
        originals_count = len(originals_list)
        hidden_originals = sum(1 for g in originals_list if g["hidden"])
        visible_originals = originals_count - hidden_originals
        total_variants = sum(len(g.get("variants") or []) for g in originals_list)
        hidden_variants = sum(
            1 for g in originals_list for v in (g.get("variants") or []) if v["hidden"]
        )
        visible_variants = sum(
            1
            for g in originals_list
            if not g["hidden"]
            for v in (g.get("variants") or [])
            if not v["hidden"]
        )
        retained_count = sum(
            1
            for g in originals_list
            if not g["hidden"] and sum(1 for v in (g.get("variants") or []) if not v["hidden"]) == 1
        )
        return {
            "originals_count": originals_count,
            "visible_originals_count": visible_originals,
            "variants_count": total_variants,
            "visible_variants_count": visible_variants,
            "retained_count": retained_count,
            "hidden_originals_count": hidden_originals,
            "hidden_variants_count": hidden_variants,
            "hidden_total_count": hidden_originals + hidden_variants,
        }

    def _handle_gallery(
        self, environ: dict[str, Any], start_response: StartResponse
    ) -> Iterable[bytes]:
        """Aggregate originals and filtered variants partitioned strictly by universe."""
        qs = urllib.parse.parse_qs(str(environ.get("QUERY_STRING", "")))
        requested_universe = (qs.get("universe") or [""])[0].strip() or None
        declared_uids = self._declared_universe_ids()
        if requested_universe and requested_universe not in declared_uids:
            return self._json_response(
                environ,
                start_response,
                "400 Bad Request",
                {"error": f"Univers inconnu : '{requested_universe}'"},
            )

        target_uids = [requested_universe] if requested_universe else declared_uids
        specs_list = [
            sp for sp in self._specs_cache.values() if _resolve_universe_id(sp.name) in target_uids
        ]

        summary_entries: list[tuple[FilterSpec, str, str]] = []

        def _list_spec_summaries(spec: FilterSpec) -> list[tuple[FilterSpec, str, str]]:
            train_cfg = spec.training
            prefix = f"{train_cfg.gcs_prefix.strip('/')}/{spec.name}/apply/"
            objs = self.gcp.gcs_list_objects(train_cfg.gcs_bucket, prefix)
            pat = re.compile(rf"^{re.escape(prefix)}(lf-apply-[^/]+)/outputs/apply_summary\.json$")
            found: list[tuple[FilterSpec, str, str]] = []
            for obj in objs:
                name = str(obj.get("name", ""))
                m = pat.match(name)
                if m:
                    found.append((spec, m.group(1), name))
            return found

        with ThreadPoolExecutor(max_workers=max(1, min(6, len(specs_list) + 2))) as pool:
            hidden_future = pool.submit(self._load_hidden_ids)
            jobs_future = pool.submit(self._list_batch_jobs_all_regions, page_size=20)
            spec_futures = [pool.submit(_list_spec_summaries, sp) for sp in specs_list]

            for fut in spec_futures:
                summary_entries.extend(fut.result())
            hidden_ids = hidden_future.result()
            raw_batch_jobs = jobs_future.result()

        # Fetch all apply_summary.json documents in parallel
        def _fetch_summary(
            entry: tuple[FilterSpec, str, str],
        ) -> tuple[FilterSpec, str, dict[str, Any] | None]:
            spec, job_id, obj_name = entry
            return spec, job_id, self.gcp.gcs_download_json(spec.training.gcs_bucket, obj_name)

        summaries: list[tuple[FilterSpec, str, dict[str, Any]]] = []
        if summary_entries:
            with ThreadPoolExecutor(max_workers=min(8, len(summary_entries))) as pool:
                for spec, job_id, doc in pool.map(_fetch_summary, summary_entries):
                    if doc and isinstance(doc.get("records"), list):
                        summaries.append((spec, job_id, doc))

        # Sort newest job_id first so canonical original metadata comes from latest run
        summaries.sort(key=lambda item: item[1], reverse=True)

        originals_by_uni: dict[str, dict[str, dict[str, Any]]] = {uid: {} for uid in target_uids}

        for spec, job_id, doc in summaries:
            train_cfg = spec.training
            ui_meta = _default_filter_ui_meta(spec)
            uni_id = str(ui_meta["universe"])
            if uni_id not in originals_by_uni:
                originals_by_uni[uni_id] = {}
            uni_map = originals_by_uni[uni_id]
            meta = doc.get("meta") if isinstance(doc.get("meta"), dict) else {}
            mode = str(meta.get("mode") or "img2img")
            created_at = _parse_job_timestamp_iso(job_id)

            for rec in doc.get("records", []):
                source_filename = str(rec.get("source_filename") or "").strip()
                if not source_filename:
                    continue
                orig_key = source_filename.lower()
                orig_id = _original_visibility_id(uni_id, orig_key)

                orig_rel = _extract_rel_from_mount(
                    str(rec.get("original_copy_path", "")),
                    train_cfg.gcs_prefix,
                    spec.name,
                    job_id,
                )
                canny_raw = rec.get("canny_path")
                canny_rel = (
                    _extract_rel_from_mount(str(canny_raw), train_cfg.gcs_prefix, spec.name, job_id)
                    if canny_raw
                    else None
                )

                if orig_key not in uni_map:
                    uni_map[orig_key] = {
                        "id": orig_id,
                        "universe": uni_id,
                        "key": orig_key,
                        "filename": source_filename,
                        "width": rec.get("width"),
                        "height": rec.get("height"),
                        "latest_at": created_at,
                        "hidden": _is_original_hidden(uni_id, orig_key, hidden_ids),
                        "thumb_url": self._build_signed_media_url(
                            environ, spec.name, job_id, orig_rel, thumb=480
                        ),
                        "full_url": self._build_signed_media_url(
                            environ, spec.name, job_id, orig_rel
                        ),
                        "download_url": self._build_signed_media_url(
                            environ,
                            spec.name,
                            job_id,
                            orig_rel,
                            download=True,
                            dl_name=source_filename,
                        ),
                        "source_ref": {
                            "spec_name": spec.name,
                            "universe": uni_id,
                            "job_id": job_id,
                            "rel_file": orig_rel,
                            "filename": source_filename,
                        },
                        "canny": None,
                        "variants": [],
                    }

                group = uni_map[orig_key]
                if created_at and created_at > str(group["latest_at"]):
                    group["latest_at"] = created_at
                if canny_rel and group["canny"] is None:
                    canny_dl = _build_variant_download_name(
                        source_filename, "canny", Path(canny_rel).name, job_id
                    )
                    group["canny"] = {
                        "id": f"{spec.name}/{job_id}/{canny_rel}",
                        "filename": Path(canny_rel).name,
                        "download_filename": canny_dl,
                        "thumb_url": self._build_signed_media_url(
                            environ, spec.name, job_id, canny_rel, thumb=480
                        ),
                        "full_url": self._build_signed_media_url(
                            environ, spec.name, job_id, canny_rel
                        ),
                        "download_url": self._build_signed_media_url(
                            environ,
                            spec.name,
                            job_id,
                            canny_rel,
                            download=True,
                            dl_name=canny_dl,
                        ),
                    }

                for var in rec.get("variants", []):
                    out_rel = _extract_rel_from_mount(
                        str(var.get("output_path", "")),
                        train_cfg.gcs_prefix,
                        spec.name,
                        job_id,
                    )
                    var_id = f"{spec.name}/{job_id}/{out_rel}"
                    is_hidden = var_id in hidden_ids
                    dl_filename = _build_variant_download_name(
                        source_filename,
                        str(ui_meta["short_level"]),
                        Path(out_rel).name,
                        job_id,
                    )
                    group["variants"].append(
                        {
                            "id": var_id,
                            "universe": uni_id,
                            "spec_name": spec.name,
                            "level": ui_meta["level"],
                            "level_label": ui_meta["level_label"],
                            "short_level": ui_meta["short_level"],
                            "filter_title": ui_meta["title"],
                            "job_id": job_id,
                            "created_at": created_at,
                            "mode": mode,
                            "strength": var.get("strength"),
                            "label": var.get("label") or f"Intensité {var.get('strength')}",
                            "lora_scale": meta.get("lora_scale"),
                            "num_inference_steps": meta.get("num_inference_steps"),
                            "guidance_scale": meta.get("guidance_scale"),
                            "seed": meta.get("seed"),
                            "prompt": rec.get("prompt") or "",
                            "filename": Path(out_rel).name,
                            "download_filename": dl_filename,
                            "hidden": is_hidden,
                            "thumb_url": self._build_signed_media_url(
                                environ, spec.name, job_id, out_rel, thumb=480
                            ),
                            "full_url": self._build_signed_media_url(
                                environ, spec.name, job_id, out_rel
                            ),
                            "download_url": self._build_signed_media_url(
                                environ,
                                spec.name,
                                job_id,
                                out_rel,
                                download=True,
                                dl_name=dl_filename,
                            ),
                        }
                    )

        universes_payload: dict[str, dict[str, Any]] = {}
        all_originals: list[dict[str, Any]] = []
        for uid in target_uids:
            uni_def = _get_universe_def(uid)
            uni_originals = list(originals_by_uni.get(uid, {}).values())
            uni_originals.sort(
                key=lambda g: (str(g["latest_at"]), str(g["filename"])), reverse=True
            )
            for group in uni_originals:
                group["variants"].sort(
                    key=lambda v: (
                        int(v["level"]),
                        str(v["mode"]),
                        float(v["strength"] or 0.0),
                        str(v["job_id"]),
                    )
                )
            universes_payload[uid] = {
                "id": uid,
                "title": uni_def["title"],
                "subtitle": uni_def["subtitle"],
                "accent": uni_def.get("accent", "sky"),
                "originals": uni_originals,
                "stats": self._compute_gallery_stats(uni_originals),
            }
            all_originals.extend(uni_originals)

        # Surface all currently active Cloud Batch apply jobs across regions with diagnosis
        active_jobs = self._extract_active_apply_jobs(raw_batch_jobs)

        response_payload: dict[str, Any] = {
            "originals": all_originals,
            "universes": universes_payload,
            "active_jobs": active_jobs,
            "stats": self._compute_gallery_stats(all_originals),
        }
        if requested_universe:
            response_payload["universe"] = requested_universe

        return self._json_response(environ, start_response, "200 OK", response_payload)

    def _handle_gallery_visibility(
        self, environ: dict[str, Any], start_response: StartResponse
    ) -> Iterable[bytes]:
        """Hide or restore gallery items non-destructively (persisted in GCS JSON)."""
        body = self._read_json_body(environ)
        raw_ids: list[str] = []
        if isinstance(body.get("ids"), list):
            raw_ids = [str(x).strip() for x in body["ids"] if str(x).strip()]
        elif body.get("id"):
            raw_ids = [str(body["id"]).strip()]
        if not raw_ids or len(raw_ids) > 200:
            return self._json_response(
                environ,
                start_response,
                "400 Bad Request",
                {"error": "Fournis entre 1 et 200 identifiants d'image."},
            )
        if "hidden" not in body or not isinstance(body["hidden"], bool):
            return self._json_response(
                environ,
                start_response,
                "400 Bad Request",
                {"error": "Le champ booléen 'hidden' (true/false) est requis."},
            )
        hide = bool(body["hidden"])
        current = self._load_hidden_ids()
        if hide:
            current.update(raw_ids)
        else:
            current.difference_update(raw_ids)
            # Also clear legacy pre-universe IDs when restoring an Amazonia original
            for item_id in raw_ids:
                if item_id.startswith("original:amazonia:"):
                    legacy_id = f"original:{item_id.removeprefix('original:amazonia:')}"
                    current.discard(legacy_id)
        saved = self._save_hidden_ids(current)
        return self._json_response(
            environ,
            start_response,
            "200 OK",
            {"hidden_ids": saved, "hidden_count": len(saved)},
        )

    def _handle_create_job(
        self,
        environ: dict[str, Any],
        start_response: StartResponse,
    ) -> Iterable[bytes]:
        body = self._read_json_body(environ)
        spec_name = str(body.get("filter", "")).strip()
        if spec_name not in self._specs_cache:
            return self._json_response(
                environ,
                start_response,
                "400 Bad Request",
                {"error": f"Filtre inconnu : '{spec_name}'"},
            )
        spec = self._specs_cache[spec_name]
        job_id = _sanitize_apply_job_id(spec.name)
        return self._json_response(
            environ,
            start_response,
            "201 Created",
            {
                "job_id": job_id,
                "spec_name": spec.name,
                "max_images": MAX_IMAGES_PER_JOB,
                "max_upload_bytes": MAX_UPLOAD_BYTES,
            },
        )

    def _handle_upload_input(
        self,
        environ: dict[str, Any],
        start_response: StartResponse,
        spec_name: str,
        job_id: str,
    ) -> Iterable[bytes]:
        if spec_name not in self._specs_cache or not SAFE_JOB_RE.match(job_id):
            return self._json_response(
                environ,
                start_response,
                "400 Bad Request",
                {"error": "Identifiant de filtre ou de job invalide."},
            )
        spec = self._specs_cache[spec_name]
        train_cfg = spec.training
        qs = urllib.parse.parse_qs(str(environ.get("QUERY_STRING", "")))
        raw_filename = (qs.get("filename") or ["image.png"])[0]
        safe_name = sanitize_upload_filename(raw_filename)

        inputs_prefix = f"{train_cfg.gcs_prefix.strip('/')}/{spec.name}/apply/{job_id}/inputs/"
        existing = self.gcp.gcs_list_objects(train_cfg.gcs_bucket, inputs_prefix)
        existing_names = {Path(str(o.get("name", ""))).name for o in existing}
        if len(existing_names) >= MAX_IMAGES_PER_JOB and safe_name not in existing_names:
            return self._json_response(
                environ,
                start_response,
                "400 Bad Request",
                {"error": f"Maximum {MAX_IMAGES_PER_JOB} images par lot atteint."},
            )

        data = self._read_body(environ, max_bytes=MAX_UPLOAD_BYTES)
        if not data:
            return self._json_response(
                environ,
                start_response,
                "400 Bad Request",
                {"error": "Fichier image vide."},
            )

        # Validate real image integrity with Pillow before storing on GCS
        try:
            with Image.open(io.BytesIO(data)) as img:
                transposed = ImageOps.exif_transpose(img)
                width, height = transposed.size
                fmt = (img.format or "PNG").upper()
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            return self._json_response(
                environ,
                start_response,
                "400 Bad Request",
                {"error": f"Fichier image invalide ({safe_name}) : {exc}"},
            )

        if safe_name in existing_names:
            stem = Path(safe_name).stem
            ext = Path(safe_name).suffix
            idx = 2
            while f"{stem}_{idx}{ext}" in existing_names:
                idx += 1
            safe_name = f"{stem}_{idx}{ext}"

        content_type = mimetypes.guess_type(safe_name)[0] or "image/png"
        obj_name = f"{inputs_prefix}{safe_name}"
        self.gcp.gcs_upload_bytes(train_cfg.gcs_bucket, obj_name, data, content_type=content_type)
        return self._json_response(
            environ,
            start_response,
            "201 Created",
            {
                "filename": safe_name,
                "size_bytes": len(data),
                "width": width,
                "height": height,
                "format": fmt,
            },
        )

    def _handle_reuse_input(
        self,
        environ: dict[str, Any],
        start_response: StartResponse,
        spec_name: str,
        job_id: str,
    ) -> Iterable[bytes]:
        """Copy an existing gallery original directly inside GCS into a new apply job's inputs."""
        if spec_name not in self._specs_cache or not SAFE_JOB_RE.match(job_id):
            return self._json_response(
                environ,
                start_response,
                "400 Bad Request",
                {"error": "Identifiant de filtre ou de job invalide."},
            )
        body = self._read_json_body(environ)
        src_spec_name = str(body.get("source_spec", "")).strip()
        src_job_id = str(body.get("source_job_id", "")).strip()
        src_rel_file = str(body.get("source_rel_file", "")).strip()
        raw_filename = str(body.get("filename") or Path(src_rel_file).name).strip()

        if (
            src_spec_name not in self._specs_cache
            or not SAFE_JOB_RE.match(src_job_id)
            or not SAFE_REL_FILE_RE.match(src_rel_file)
            or ".." in Path(src_rel_file).parts
        ):
            return self._json_response(
                environ,
                start_response,
                "400 Bad Request",
                {"error": "Référence d'image originale invalide."},
            )

        dst_spec = self._specs_cache[spec_name]
        src_spec = self._specs_cache[src_spec_name]
        dst_cfg = dst_spec.training
        src_cfg = src_spec.training

        safe_name = sanitize_upload_filename(raw_filename)
        inputs_prefix = f"{dst_cfg.gcs_prefix.strip('/')}/{dst_spec.name}/apply/{job_id}/inputs/"
        existing = self.gcp.gcs_list_objects(dst_cfg.gcs_bucket, inputs_prefix)
        existing_names = {Path(str(o.get("name", ""))).name for o in existing}
        if len(existing_names) >= MAX_IMAGES_PER_JOB and safe_name not in existing_names:
            return self._json_response(
                environ,
                start_response,
                "400 Bad Request",
                {"error": f"Maximum {MAX_IMAGES_PER_JOB} images par lot atteint."},
            )
        if safe_name in existing_names:
            stem = Path(safe_name).stem
            ext = Path(safe_name).suffix
            idx = 2
            while f"{stem}_{idx}{ext}" in existing_names:
                idx += 1
            safe_name = f"{stem}_{idx}{ext}"

        src_obj = (
            f"{src_cfg.gcs_prefix.strip('/')}/{src_spec.name}/apply/{src_job_id}/{src_rel_file}"
        )
        dst_obj = f"{inputs_prefix}{safe_name}"
        self.gcp.gcs_copy_object(src_cfg.gcs_bucket, src_obj, dst_cfg.gcs_bucket, dst_obj)
        return self._json_response(
            environ,
            start_response,
            "201 Created",
            {"filename": safe_name, "reused": True},
        )

    def _handle_submit_job(
        self,
        environ: dict[str, Any],
        start_response: StartResponse,
        spec_name: str,
        job_id: str,
    ) -> Iterable[bytes]:
        if spec_name not in self._specs_cache or not SAFE_JOB_RE.match(job_id):
            return self._json_response(
                environ,
                start_response,
                "400 Bad Request",
                {"error": "Identifiant de filtre ou de job invalide."},
            )

        spec = self._specs_cache[spec_name]
        train_cfg = spec.training
        body = self._read_json_body(environ)

        mode = str(body.get("mode", "controlnet_canny")).strip()
        if mode not in VALID_APPLY_MODES:
            return self._json_response(
                environ,
                start_response,
                "400 Bad Request",
                {"error": f"Mode invalide '{mode}'. Attendu : {', '.join(VALID_APPLY_MODES)}"},
            )

        raw_strengths = body.get("strengths")
        if not isinstance(raw_strengths, list) or not (
            1 <= len(raw_strengths) <= MAX_STRENGTHS_PER_JOB
        ):
            msg = f"Fournis entre 1 et {MAX_STRENGTHS_PER_JOB} valeurs d'intensité (0.05 à 0.98)."
            return self._json_response(environ, start_response, "400 Bad Request", {"error": msg})
        strengths: list[float] = []
        for s in raw_strengths:
            val = float(s)
            if not (0.05 <= val <= 0.98):
                return self._json_response(
                    environ,
                    start_response,
                    "400 Bad Request",
                    {"error": f"Intensité invalide ({val}) : doit être entre 0.05 et 0.98."},
                )
            strengths.append(round(val, 3))

        lora_scale = float(body.get("lora_scale", 1.15 if mode == "controlnet_canny" else 0.85))
        if not (0.1 <= lora_scale <= 2.5):
            return self._json_response(
                environ,
                start_response,
                "400 Bad Request",
                {"error": "lora_scale doit être entre 0.1 et 2.5."},
            )

        num_steps = int(body.get("num_inference_steps", 30))
        if not (10 <= num_steps <= 60):
            return self._json_response(
                environ,
                start_response,
                "400 Bad Request",
                {"error": "num_inference_steps doit être entre 10 et 60."},
            )

        guidance_scale = float(
            body.get("guidance_scale", 7.0 if mode == "controlnet_canny" else 6.5)
        )
        if not (1.0 <= guidance_scale <= 20.0):
            return self._json_response(
                environ,
                start_response,
                "400 Bad Request",
                {"error": "guidance_scale doit être entre 1.0 et 20.0."},
            )

        control_guidance_end = float(body.get("control_guidance_end", 0.85))
        if not (0.1 <= control_guidance_end <= 1.0):
            return self._json_response(
                environ,
                start_response,
                "400 Bad Request",
                {"error": "control_guidance_end doit être entre 0.1 et 1.0."},
            )

        canny_low = int(body.get("canny_low_threshold", 80))
        canny_high = int(body.get("canny_high_threshold", 180))
        if not (10 <= canny_low < canny_high <= 255):
            return self._json_response(
                environ,
                start_response,
                "400 Bad Request",
                {"error": "Seuils Canny invalides (10 <= low < high <= 255)."},
            )

        seed = int(body.get("seed", train_cfg.seed))
        if seed < 0 or seed > 2_147_483_647:
            return self._json_response(
                environ,
                start_response,
                "400 Bad Request",
                {"error": "seed doit être un entier positif."},
            )

        auto_prompt = bool(body.get("auto_prompt", True))
        prompt_override = str(body.get("prompt_override") or "").strip()
        negative_prompt = str(body.get("negative_prompt") or ANTI_PHOTO_NEGATIVE_PROMPT).strip()

        requested_region = str(body.get("gcp_region") or train_cfg.gcp_region).strip()
        if requested_region not in ALLOWED_GPU_REGIONS:
            return self._json_response(
                environ,
                start_response,
                "400 Bad Request",
                {
                    "error": (
                        f"Région GPU invalide '{requested_region}'. "
                        f"Autorisées : {', '.join(ALLOWED_GPU_REGIONS)}."
                    )
                },
            )

        gcs_rel_base = f"{train_cfg.gcs_prefix.strip('/')}/{spec.name}/apply/{job_id}"
        inputs_prefix = f"{gcs_rel_base}/inputs/"
        input_objs = [
            obj
            for obj in self.gcp.gcs_list_objects(train_cfg.gcs_bucket, inputs_prefix)
            if Path(str(obj.get("name", ""))).suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
        ]
        input_objs.sort(key=lambda o: str(o.get("name", "")))
        if not input_objs:
            return self._json_response(
                environ,
                start_response,
                "400 Bad Request",
                {"error": "Aucune image trouvée pour ce lot. Charge d'abord au moins une image."},
            )
        if len(input_objs) > MAX_IMAGES_PER_JOB:
            return self._json_response(
                environ,
                start_response,
                "400 Bad Request",
                {"error": f"Trop d'images ({len(input_objs)} > {MAX_IMAGES_PER_JOB})."},
            )

        checkpoints = _discover_checkpoints_for_spec(self.gcp, spec)
        if not checkpoints:
            return self._json_response(
                environ,
                start_response,
                "404 Not Found",
                {"error": f"Aucun poids .safetensors entraîné trouvé sur GCS pour '{spec.name}'."},
            )
        requested_lora = str(body.get("lora_gcs_uri") or "").strip()
        valid_uris = {cp["gcs_uri"] for cp in checkpoints}
        if requested_lora:
            if requested_lora not in valid_uris:
                return self._json_response(
                    environ,
                    start_response,
                    "400 Bad Request",
                    {"error": "Le checkpoint LoRA sélectionné est introuvable pour ce filtre."},
                )
            resolved_lora_uri = requested_lora
        else:
            resolved_lora_uri = str(checkpoints[0]["gcs_uri"])
        lora_mount_path = gcs_uri_to_mount_path(resolved_lora_uri, train_cfg.gcs_bucket)

        mount_base = f"{GCS_MOUNT_ROOT}/{gcs_rel_base}"
        ui_meta = _default_filter_ui_meta(spec)
        uni_id = str(ui_meta["universe"])
        uni_def = _get_universe_def(uni_id)
        cn_prompt_suffix = str(
            ui_meta.get("controlnet_prompt_suffix")
            or uni_def.get("controlnet_prompt_suffix")
            or DEFAULT_CONTROLNET_PROMPT_SUFFIX
        ).strip()

        prompt_warnings: list[str] = []
        active_describer: DescriberFn | None = None
        if not prompt_override and auto_prompt:
            active_describer = self.describer_factory(spec, self.gcp.project_id)

        def _build_item(obj: dict[str, Any]) -> dict[str, str]:
            obj_name = str(obj["name"])
            filename = Path(obj_name).name
            if prompt_override:
                clean_p = prompt_override
                if spec.trigger_word.lower() not in clean_p.lower():
                    clean_p = f"{spec.trigger_word}, {clean_p}"
                if (
                    mode == "controlnet_canny"
                    and cn_prompt_suffix
                    and cn_prompt_suffix.lower() not in clean_p.lower()
                ):
                    clean_p = f"{clean_p}, {cn_prompt_suffix}"
                prompt_text = clean_p
            elif active_describer is not None:
                try:
                    downloaded = self.gcp.gcs_download_bytes(train_cfg.gcs_bucket, obj_name)
                    if downloaded is None:
                        raise FileNotFoundError(obj_name)
                    raw_bytes, _ = downloaded
                    with Image.open(io.BytesIO(raw_bytes)) as opened:
                        opened.load()
                        prompt_text = describe_pil_image_prompt(
                            opened,
                            filename,
                            spec,
                            active_describer,
                            mode=mode,
                            style_prompt_suffix=cn_prompt_suffix,
                        )
                except Exception as exc:  # noqa: BLE001
                    prompt_warnings.append(f"{filename}: fallback prompt ({exc})")
                    fallback = f"{spec.trigger_word}, full shot"
                    if mode == "controlnet_canny" and cn_prompt_suffix:
                        fallback = f"{fallback}, {cn_prompt_suffix}"
                    prompt_text = fallback
            else:
                prompt_text = f"{spec.trigger_word}, full shot"
                if mode == "controlnet_canny" and cn_prompt_suffix:
                    prompt_text = f"{prompt_text}, {cn_prompt_suffix}"

            return {
                "filename": filename,
                "input_mount_path": f"{mount_base}/inputs/{filename}",
                "prompt": prompt_text,
            }

        if active_describer is not None and len(input_objs) > 1:
            with ThreadPoolExecutor(max_workers=min(3, len(input_objs))) as pool:
                config_items = list(pool.map(_build_item, input_objs))
        else:
            config_items = [_build_item(o) for o in input_objs]

        worker_bytes = self.worker_script_path.read_bytes()
        self.gcp.gcs_upload_bytes(
            train_cfg.gcs_bucket,
            f"{gcs_rel_base}/worker_apply.py",
            worker_bytes,
            content_type="text/x-python",
        )

        apply_cfg = {
            "spec_name": spec.name,
            "gcp_region": requested_region,
            "mode": mode,
            "trigger_word": spec.trigger_word,
            "base_model": SDXL_BASE_MODEL,
            "controlnet_model": CONTROLNET_CANNY_SDXL_MODEL,
            "control_guidance_end": control_guidance_end,
            "canny_low_threshold": canny_low,
            "canny_high_threshold": canny_high,
            "lora_mount_path": lora_mount_path,
            "output_mount_dir": f"{mount_base}/outputs",
            "lora_scale": lora_scale,
            "strengths": strengths,
            "num_inference_steps": num_steps,
            "guidance_scale": guidance_scale,
            "negative_prompt": negative_prompt,
            "seed": seed,
            "items": config_items,
        }
        self.gcp.gcs_upload_bytes(
            train_cfg.gcs_bucket,
            f"{gcs_rel_base}/apply_config.json",
            json.dumps(apply_cfg, indent=2).encode("utf-8"),
            content_type="application/json",
        )

        # Artifact Registry worker image always lives in spec.training.gcp_region (europe-west4)
        image_uri = worker_image_uri(
            self.gcp.project_id,
            train_cfg.gcp_region,
            train_cfg.artifact_registry_repo,
            self.image_tag,
        )
        duration = min(DEFAULT_APPLY_DURATION_SECONDS, train_cfg.max_run_duration_seconds)
        batch_spec = build_apply_batch_job_spec(
            spec,
            image_uri=image_uri,
            worker_script_mount_path=f"{mount_base}/worker_apply.py",
            config_mount_path=f"{mount_base}/apply_config.json",
            max_run_duration_seconds=duration,
            labels={
                "app": "lora-factory",
                "universe": uni_id,
                "filter": spec.name,
                "mode": mode,
                "region": requested_region,
                "source": "web-ui",
            },
        )
        self.gcp.gcs_upload_bytes(
            train_cfg.gcs_bucket,
            f"{gcs_rel_base}/batch_job.json",
            json.dumps(batch_spec, indent=2).encode("utf-8"),
            content_type="application/json",
        )

        # Check whether another GPU job is already active (project quota = 1 concurrent L4)
        other_active_count = 0
        try:
            existing_active = self._extract_active_apply_jobs(
                self._list_batch_jobs_all_regions(page_size=15)
            )
            other_active_count = sum(1 for j in existing_active if j["job_id"] != job_id)
        except Exception:  # noqa: BLE001
            other_active_count = 0

        submitted_job = self.gcp.batch_submit_job(requested_region, job_id, batch_spec)
        state = str((submitted_job.get("status") or {}).get("state") or "QUEUED")
        quota_warning: str | None = None
        if other_active_count >= MAX_CONCURRENT_GPUS:
            quota_warning = (
                f"{other_active_count} autre(s) traitement(s) GPU déjà actif(s) "
                f"(quota projet : {MAX_CONCURRENT_GPUS} GPU L4 simultané). "
                "Ce lot démarrera automatiquement dès que le GPU se libère."
            )
        console_url = (
            f"https://console.cloud.google.com/storage/browser/{train_cfg.gcs_bucket}/"
            f"{gcs_rel_base}/outputs"
        )
        return self._json_response(
            environ,
            start_response,
            "202 Accepted",
            {
                "job_id": job_id,
                "spec_name": spec.name,
                "universe": uni_id,
                "universe_title": uni_def["title"],
                "filter_title": f"{ui_meta['level_label']} — {ui_meta['title']}",
                "region": requested_region,
                "mode": mode,
                "state": state,
                "input_count": len(config_items),
                "strengths": strengths,
                "lora_scale": lora_scale,
                "lora_gcs_uri": resolved_lora_uri,
                "items": config_items,
                "prompt_warnings": prompt_warnings,
                "active_gpu_jobs_count": other_active_count,
                "quota_warning": quota_warning,
                "console_url": console_url,
            },
        )

    def _handle_list_jobs(
        self,
        environ: dict[str, Any],
        start_response: StartResponse,
    ) -> Iterable[bytes]:
        default_reg = self._default_region()
        raw_jobs = self._list_batch_jobs_all_regions(page_size=30)
        items: list[dict[str, Any]] = []
        for job in raw_jobs:
            full_name = str(job.get("name", ""))
            job_id = full_name.rsplit("/", 1)[-1]
            if not job_id.startswith("lf-apply-"):
                continue
            spec_name = _infer_spec_from_batch_job(job)
            if not spec_name or spec_name not in self._specs_cache:
                continue
            status = job.get("status") or {}
            labels = job.get("labels") or {}
            ui_meta = _default_filter_ui_meta(self._specs_cache[spec_name])
            uni_id = str(ui_meta["universe"])
            uni_def = _get_universe_def(uni_id)
            items.append(
                {
                    "job_id": job_id,
                    "spec_name": spec_name,
                    "universe": uni_id,
                    "universe_title": uni_def["title"],
                    "filter_title": f"{ui_meta['level_label']} — {ui_meta['title']}",
                    "region": _extract_region_from_batch_job(job, default_reg),
                    "mode": labels.get("mode", ""),
                    "state": str(status.get("state", "UNKNOWN")),
                    "create_time": job.get("createTime"),
                    "update_time": job.get("updateTime"),
                }
            )
            if len(items) >= 20:
                break

        return self._json_response(environ, start_response, "200 OK", {"jobs": items})

    def _handle_get_job(
        self,
        environ: dict[str, Any],
        start_response: StartResponse,
        spec_name: str,
        job_id: str,
    ) -> Iterable[bytes]:
        if spec_name not in self._specs_cache or not SAFE_JOB_RE.match(job_id):
            return self._json_response(
                environ,
                start_response,
                "400 Bad Request",
                {"error": "Identifiant de filtre ou de job invalide."},
            )
        spec = self._specs_cache[spec_name]
        train_cfg = spec.training
        qs = urllib.parse.parse_qs(str(environ.get("QUERY_STRING", "")))
        region_hint = (qs.get("region") or [""])[0].strip() or None
        batch_job, resolved_region = self._get_batch_job_with_region(
            job_id,
            preferred_region=region_hint if region_hint in ALLOWED_GPU_REGIONS else None,
        )
        if batch_job is None:
            return self._json_response(
                environ,
                start_response,
                "404 Not Found",
                {"error": f"Job introuvable : {job_id}"},
            )

        status_block = batch_job.get("status") or {}
        state = str(status_block.get("state", "UNKNOWN"))
        events = [
            {
                "time": ev.get("eventTime"),
                "type": ev.get("type"),
                "description": ev.get("description"),
            }
            for ev in (status_block.get("statusEvents") or [])
        ]

        gcs_rel_base = f"{train_cfg.gcs_prefix.strip('/')}/{spec.name}/apply/{job_id}"
        other_active_jobs: list[dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=3) as pool:
            cfg_fut = pool.submit(
                self.gcp.gcs_download_json,
                train_cfg.gcs_bucket,
                f"{gcs_rel_base}/apply_config.json",
            )
            sum_fut = pool.submit(
                self.gcp.gcs_download_json,
                train_cfg.gcs_bucket,
                f"{gcs_rel_base}/outputs/apply_summary.json",
            )
            active_fut = (
                pool.submit(self._list_batch_jobs_all_regions, page_size=15)
                if state in ("QUEUED", "SCHEDULED")
                else None
            )
            apply_cfg = cfg_fut.result()
            summary = sum_fut.result()
            if active_fut is not None:
                try:
                    raw_all = active_fut.result()
                    other_active_jobs = [
                        {
                            "job_id": j["job_id"],
                            "spec_name": j["spec_name"],
                            "filter_title": j["filter_title"],
                            "state": j["state"],
                            "region": j["region"],
                            "create_time": j["create_time"],
                        }
                        for j in self._extract_active_apply_jobs(raw_all)
                        if j["job_id"] != job_id
                    ]
                except Exception:  # noqa: BLE001
                    other_active_jobs = []

        status_info = _diagnose_batch_status(
            state,
            events,
            region=resolved_region,
            other_active_jobs=other_active_jobs,
            current_create_time=batch_job.get("createTime"),
        )

        signed_records: list[dict[str, Any]] = []
        gallery_url: str | None = None
        if summary and isinstance(summary.get("records"), list):
            for rec in summary["records"]:
                orig_rel = _extract_rel_from_mount(
                    str(rec.get("original_copy_path", "")),
                    train_cfg.gcs_prefix,
                    spec.name,
                    job_id,
                )
                canny_raw = rec.get("canny_path")
                canny_url: str | None = None
                if canny_raw:
                    canny_rel = _extract_rel_from_mount(
                        str(canny_raw), train_cfg.gcs_prefix, spec.name, job_id
                    )
                    canny_url = self._build_signed_media_url(environ, spec.name, job_id, canny_rel)

                variants_out: list[dict[str, Any]] = []
                for var in rec.get("variants", []):
                    out_rel = _extract_rel_from_mount(
                        str(var.get("output_path", "")),
                        train_cfg.gcs_prefix,
                        spec.name,
                        job_id,
                    )
                    variants_out.append(
                        {
                            "strength": var.get("strength"),
                            "label": var.get("label"),
                            "filename": Path(out_rel).name,
                            "preview_url": self._build_signed_media_url(
                                environ, spec.name, job_id, out_rel, download=False
                            ),
                            "download_url": self._build_signed_media_url(
                                environ, spec.name, job_id, out_rel, download=True
                            ),
                        }
                    )

                signed_records.append(
                    {
                        "source_filename": rec.get("source_filename"),
                        "width": rec.get("width"),
                        "height": rec.get("height"),
                        "prompt": rec.get("prompt"),
                        "original_url": self._build_signed_media_url(
                            environ, spec.name, job_id, orig_rel, download=False
                        ),
                        "canny_url": canny_url,
                        "variants": variants_out,
                    }
                )
            if state == "SUCCEEDED":
                gallery_url = self._build_signed_media_url(
                    environ, spec.name, job_id, "outputs/gallery.html", download=False
                )

        ui_meta = _default_filter_ui_meta(spec)
        uni_id = str(ui_meta["universe"])
        uni_def = _get_universe_def(uni_id)
        return self._json_response(
            environ,
            start_response,
            "200 OK",
            {
                "job_id": job_id,
                "spec_name": spec.name,
                "universe": uni_id,
                "universe_title": uni_def["title"],
                "filter_title": f"{ui_meta['level_label']} — {ui_meta['title']}",
                "region": resolved_region,
                "state": state,
                "status_info": status_info,
                "other_active_jobs": other_active_jobs,
                "create_time": batch_job.get("createTime"),
                "update_time": batch_job.get("updateTime"),
                "events": events,
                "config": {
                    "mode": (apply_cfg or {}).get("mode")
                    or (summary or {}).get("meta", {}).get("mode"),
                    "lora_scale": (apply_cfg or {}).get("lora_scale"),
                    "strengths": (apply_cfg or {}).get("strengths") or [],
                    "num_inference_steps": (apply_cfg or {}).get("num_inference_steps"),
                    "guidance_scale": (apply_cfg or {}).get("guidance_scale"),
                    "seed": (apply_cfg or {}).get("seed"),
                    "expected_count": len((apply_cfg or {}).get("items") or []),
                },
                "completed_count": len(signed_records),
                "records": signed_records,
                "gallery_url": gallery_url,
            },
        )

    def _handle_cancel_job(
        self,
        environ: dict[str, Any],
        start_response: StartResponse,
        spec_name: str,
        job_id: str,
    ) -> Iterable[bytes]:
        """Cancel/delete an active Cloud Batch job (idempotent on already-finished jobs)."""
        if spec_name not in self._specs_cache or not SAFE_JOB_RE.match(job_id):
            return self._json_response(
                environ,
                start_response,
                "400 Bad Request",
                {"error": "Identifiant de filtre ou de job invalide."},
            )
        body = self._read_json_body(environ)
        region_hint = str(body.get("region") or "").strip() or None
        batch_job, resolved_region = self._get_batch_job_with_region(
            job_id,
            preferred_region=region_hint if region_hint in ALLOWED_GPU_REGIONS else None,
        )
        if batch_job is None:
            return self._json_response(
                environ,
                start_response,
                "404 Not Found",
                {"error": f"Job introuvable : {job_id}"},
            )

        current_state = str((batch_job.get("status") or {}).get("state", "UNKNOWN"))
        if current_state in ("SUCCEEDED", "FAILED", "DELETION_IN_PROGRESS"):
            return self._json_response(
                environ,
                start_response,
                "200 OK",
                {
                    "job_id": job_id,
                    "spec_name": spec_name,
                    "region": resolved_region,
                    "state": current_state,
                    "cancelled": current_state == "DELETION_IN_PROGRESS",
                },
            )

        self.gcp.batch_delete_job(resolved_region, job_id)
        return self._json_response(
            environ,
            start_response,
            "200 OK",
            {
                "job_id": job_id,
                "spec_name": spec_name,
                "region": resolved_region,
                "state": "DELETION_IN_PROGRESS",
                "cancelled": True,
            },
        )

    def _handle_retry_job(
        self,
        environ: dict[str, Any],
        start_response: StartResponse,
        spec_name: str,
        job_id: str,
    ) -> Iterable[bytes]:
        """Retry an apply job (optionally on fallback GPU region) via server-side GCS copy."""
        if spec_name not in self._specs_cache or not SAFE_JOB_RE.match(job_id):
            return self._json_response(
                environ,
                start_response,
                "400 Bad Request",
                {"error": "Identifiant de filtre ou de job invalide."},
            )
        spec = self._specs_cache[spec_name]
        train_cfg = spec.training
        body = self._read_json_body(environ)

        old_rel_base = f"{train_cfg.gcs_prefix.strip('/')}/{spec.name}/apply/{job_id}"
        old_cfg = self.gcp.gcs_download_json(
            train_cfg.gcs_bucket, f"{old_rel_base}/apply_config.json"
        )
        if not old_cfg or not isinstance(old_cfg.get("items"), list) or not old_cfg["items"]:
            return self._json_response(
                environ,
                start_response,
                "404 Not Found",
                {"error": f"Configuration introuvable sur GCS pour le job '{job_id}'."},
            )

        orig_region_hint = str(old_cfg.get("gcp_region") or train_cfg.gcp_region).strip()
        orig_job, orig_region = self._get_batch_job_with_region(
            job_id,
            preferred_region=orig_region_hint if orig_region_hint in ALLOWED_GPU_REGIONS else None,
        )

        requested_region = str(body.get("region") or "").strip()
        if requested_region:
            if requested_region not in ALLOWED_GPU_REGIONS:
                return self._json_response(
                    environ,
                    start_response,
                    "400 Bad Request",
                    {
                        "error": (
                            f"Région GPU invalide '{requested_region}'. "
                            f"Autorisées : {', '.join(ALLOWED_GPU_REGIONS)}."
                        )
                    },
                )
            target_region = requested_region
        else:
            target_region = orig_region

        cancel_original = bool(body.get("cancel_original", True))
        cancelled_previous = False
        if cancel_original and orig_job is not None:
            orig_state = str((orig_job.get("status") or {}).get("state", "UNKNOWN"))
            if orig_state in ACTIVE_BATCH_STATES:
                self.gcp.batch_delete_job(orig_region, job_id)
                cancelled_previous = True

        new_job_id = _sanitize_apply_job_id(spec.name)
        if new_job_id == job_id:
            next_ts = (datetime.now(UTC) + timedelta(seconds=1)).strftime("%Y%m%d-%H%M%S")
            slug = re.sub(r"[^a-z0-9-]+", "-", spec.name.lower()).strip("-")[:28]
            new_job_id = f"lf-apply-{slug}-{next_ts}"

        new_rel_base = f"{train_cfg.gcs_prefix.strip('/')}/{spec.name}/apply/{new_job_id}"
        new_mount_base = f"{GCS_MOUNT_ROOT}/{new_rel_base}"

        # Copy all input images server-side in GCS (zero re-upload, preserves Gemini prompts)
        items_to_copy: list[tuple[str, str]] = []
        new_items: list[dict[str, str]] = []
        for raw_item in old_cfg["items"]:
            filename = Path(str(raw_item.get("filename", "")).replace("\\", "/")).name
            if not filename:
                continue
            items_to_copy.append(
                (f"{old_rel_base}/inputs/{filename}", f"{new_rel_base}/inputs/{filename}")
            )
            new_items.append(
                {
                    "filename": filename,
                    "input_mount_path": f"{new_mount_base}/inputs/{filename}",
                    "prompt": str(raw_item.get("prompt") or f"{spec.trigger_word}, full shot"),
                }
            )
        if not new_items:
            return self._json_response(
                environ,
                start_response,
                "400 Bad Request",
                {"error": "Aucune image valide à relancer dans ce lot."},
            )

        def _copy_one(pair: tuple[str, str]) -> None:
            self.gcp.gcs_copy_object(train_cfg.gcs_bucket, pair[0], train_cfg.gcs_bucket, pair[1])

        with ThreadPoolExecutor(max_workers=min(4, len(items_to_copy))) as pool:
            list(pool.map(_copy_one, items_to_copy))

        worker_bytes = self.worker_script_path.read_bytes()
        self.gcp.gcs_upload_bytes(
            train_cfg.gcs_bucket,
            f"{new_rel_base}/worker_apply.py",
            worker_bytes,
            content_type="text/x-python",
        )

        new_cfg = dict(old_cfg)
        new_cfg["gcp_region"] = target_region
        new_cfg["output_mount_dir"] = f"{new_mount_base}/outputs"
        new_cfg["items"] = new_items
        new_cfg["retried_from"] = job_id
        self.gcp.gcs_upload_bytes(
            train_cfg.gcs_bucket,
            f"{new_rel_base}/apply_config.json",
            json.dumps(new_cfg, indent=2).encode("utf-8"),
            content_type="application/json",
        )

        # Artifact Registry worker image always lives in spec.training.gcp_region (europe-west4)
        image_uri = worker_image_uri(
            self.gcp.project_id,
            train_cfg.gcp_region,
            train_cfg.artifact_registry_repo,
            self.image_tag,
        )
        duration = min(DEFAULT_APPLY_DURATION_SECONDS, train_cfg.max_run_duration_seconds)
        mode = str(new_cfg.get("mode") or "controlnet_canny")
        ui_meta = _default_filter_ui_meta(spec)
        uni_id = str(ui_meta["universe"])
        uni_def = _get_universe_def(uni_id)
        batch_spec = build_apply_batch_job_spec(
            spec,
            image_uri=image_uri,
            worker_script_mount_path=f"{new_mount_base}/worker_apply.py",
            config_mount_path=f"{new_mount_base}/apply_config.json",
            max_run_duration_seconds=duration,
            labels={
                "app": "lora-factory",
                "universe": uni_id,
                "filter": spec.name,
                "mode": mode,
                "region": target_region,
                "source": "web-ui",
            },
        )
        self.gcp.gcs_upload_bytes(
            train_cfg.gcs_bucket,
            f"{new_rel_base}/batch_job.json",
            json.dumps(batch_spec, indent=2).encode("utf-8"),
            content_type="application/json",
        )

        submitted_job = self.gcp.batch_submit_job(target_region, new_job_id, batch_spec)
        state = str((submitted_job.get("status") or {}).get("state") or "QUEUED")
        console_url = (
            f"https://console.cloud.google.com/storage/browser/{train_cfg.gcs_bucket}/"
            f"{new_rel_base}/outputs"
        )
        return self._json_response(
            environ,
            start_response,
            "202 Accepted",
            {
                "job_id": new_job_id,
                "previous_job_id": job_id,
                "cancelled_previous": cancelled_previous,
                "spec_name": spec.name,
                "universe": uni_id,
                "universe_title": uni_def["title"],
                "filter_title": f"{ui_meta['level_label']} — {ui_meta['title']}",
                "region": target_region,
                "mode": mode,
                "state": state,
                "input_count": len(new_items),
                "console_url": console_url,
            },
        )

    def _handle_media(
        self,
        environ: dict[str, Any],
        start_response: StartResponse,
    ) -> Iterable[bytes]:
        qs = urllib.parse.parse_qs(str(environ.get("QUERY_STRING", "")))
        spec_name = (qs.get("spec") or [""])[0]
        job_id = (qs.get("job") or [""])[0]
        rel_file = (qs.get("file") or [""])[0]
        exp_raw = (qs.get("exp") or ["0"])[0]
        sig = (qs.get("sig") or [""])[0]
        download = (qs.get("download") or ["0"])[0] == "1"
        thumb_raw = (qs.get("thumb") or [""])[0].strip()
        dl_name_raw = (qs.get("dl_name") or [""])[0].strip()

        if (
            spec_name not in self._specs_cache
            or not SAFE_SPEC_RE.match(spec_name)
            or not SAFE_JOB_RE.match(job_id)
            or not SAFE_REL_FILE_RE.match(rel_file)
            or ".." in Path(rel_file).parts
        ):
            return self._json_response(
                environ, start_response, "400 Bad Request", {"error": "Paramètres média invalides."}
            )

        try:
            exp = int(exp_raw)
        except ValueError:
            return self._json_response(
                environ, start_response, "400 Bad Request", {"error": "Paramètre exp invalide."}
            )

        if not self.access_token or not _verify_media_token(
            self.access_token, spec_name, job_id, rel_file, exp, sig
        ):
            return self._json_response(
                environ,
                start_response,
                "403 Forbidden",
                {"error": "Lien média expiré ou invalide."},
            )

        spec = self._specs_cache[spec_name]
        train_cfg = spec.training
        obj_name = f"{train_cfg.gcs_prefix.strip('/')}/{spec.name}/apply/{job_id}/{rel_file}"
        downloaded = self.gcp.gcs_download_bytes(train_cfg.gcs_bucket, obj_name)
        if downloaded is None:
            return self._json_response(
                environ, start_response, "404 Not Found", {"error": "Fichier introuvable."}
            )
        payload, gcs_ctype = downloaded
        guessed = mimetypes.guess_type(rel_file)[0]
        content_type = guessed or gcs_ctype or "application/octet-stream"
        cache_ttl = 300

        if thumb_raw and not download:
            try:
                thumb_px = max(MIN_THUMB_PX, min(MAX_THUMB_PX, int(thumb_raw)))
                payload = _make_jpeg_thumbnail(payload, thumb_px)
                content_type = "image/jpeg"
                cache_ttl = 86400
            except (ValueError, OSError, UnidentifiedImageError):
                pass

        headers: list[tuple[str, str]] = [
            ("Content-Type", content_type),
            ("Content-Length", str(len(payload))),
            ("Cache-Control", f"private, max-age={cache_ttl}"),
            *self._cors_headers(environ),
        ]
        if download:
            safe_dl = _sanitize_download_name(dl_name_raw or rel_file, Path(rel_file).name)
            headers.append(("Content-Disposition", f'attachment; filename="{safe_dl}"'))
        start_response("200 OK", headers)
        return [payload]

    # ------------------------------------------------------------------
    # WSGI Entrypoint
    # ------------------------------------------------------------------

    def __call__(self, environ: dict[str, Any], start_response: StartResponse) -> Iterable[bytes]:
        method = str(environ.get("REQUEST_METHOD", "GET")).upper()
        path = str(environ.get("PATH_INFO", "/")).rstrip("/") or "/"

        if method == "OPTIONS":
            start_response("204 No Content", self._cors_headers(environ))
            return [b""]

        try:
            if method == "GET" and path in ("/", "/api/health"):
                return self._json_response(
                    environ,
                    start_response,
                    "200 OK",
                    {"status": "ok", "service": "lora-factory-web-api", "version": "2.3.0"},
                )

            if method == "GET" and path == "/api/media":
                return self._handle_media(environ, start_response)

            if not self._is_authorized(environ):
                return self._json_response(
                    environ,
                    start_response,
                    "401 Unauthorized",
                    {"error": "Mot de passe / jeton d'accès requis ou invalide."},
                )

            if method == "GET" and path == "/api/filters":
                return self._handle_filters(environ, start_response)

            if method == "GET" and path == "/api/gallery":
                return self._handle_gallery(environ, start_response)

            if method == "POST" and path == "/api/gallery/visibility":
                return self._handle_gallery_visibility(environ, start_response)

            if method == "POST" and path == "/api/jobs":
                return self._handle_create_job(environ, start_response)

            if method == "GET" and path == "/api/jobs":
                return self._handle_list_jobs(environ, start_response)

            parts = [p for p in path.split("/") if p]
            if len(parts) == 4 and parts[0] == "api" and parts[1] == "jobs":
                spec_name, job_id = parts[2], parts[3]
                if method == "GET":
                    return self._handle_get_job(environ, start_response, spec_name, job_id)

            if len(parts) == 5 and parts[0] == "api" and parts[1] == "jobs":
                spec_name, job_id, action = parts[2], parts[3], parts[4]
                if method == "POST" and action == "inputs":
                    return self._handle_upload_input(environ, start_response, spec_name, job_id)
                if method == "POST" and action == "reuse":
                    return self._handle_reuse_input(environ, start_response, spec_name, job_id)
                if method == "POST" and action == "submit":
                    return self._handle_submit_job(environ, start_response, spec_name, job_id)
                if method == "POST" and action == "cancel":
                    return self._handle_cancel_job(environ, start_response, spec_name, job_id)
                if method == "POST" and action == "retry":
                    return self._handle_retry_job(environ, start_response, spec_name, job_id)

            return self._json_response(
                environ, start_response, "404 Not Found", {"error": f"Route inconnue : {path}"}
            )
        except ValueError as exc:
            return self._json_response(
                environ, start_response, "400 Bad Request", {"error": str(exc)}
            )
        except GcpRestError as exc:
            status = (
                f"{exc.status_code} Upstream Error"
                if 400 <= exc.status_code < 600
                else "502 Bad Gateway"
            )
            return self._json_response(environ, start_response, status, {"error": str(exc)})
        except Exception as exc:  # noqa: BLE001
            return self._json_response(
                environ,
                start_response,
                "500 Internal Server Error",
                {"error": f"Erreur interne : {exc}"},
            )


def create_app() -> LoraStudioApp:
    """Factory used by gunicorn (`gunicorn web_api.app:application`)."""
    return LoraStudioApp()


_APP_SINGLETON: LoraStudioApp | None = None


def application(environ: dict[str, Any], start_response: StartResponse) -> Iterable[bytes]:
    """Lazy-initialized WSGI callable for gunicorn on Cloud Run."""
    global _APP_SINGLETON
    if _APP_SINGLETON is None:
        _APP_SINGLETON = create_app()
    return _APP_SINGLETON(environ, start_response)
