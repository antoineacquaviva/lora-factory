"""Multi-scale Vertex AI Gemini visual extraction and local Pillow crop pipeline."""

from __future__ import annotations

import hashlib
import json
import math
import re
import subprocess
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from google.genai import types
from PIL import Image, ImageOps
from pydantic import BaseModel, Field

from lora_factory.geometry import (
    CandidateBox,
    apply_neutral_background,
    deduplicate_candidates_iou,
    fit_box_to_nearest_bucket,
)
from lora_factory.schemas import (
    BoundingBox2D,
    CropRecord,
    CropScale,
    DatasetManifest,
    FilterMode,
    FilterSpec,
    SourceImageRecord,
)
from lora_factory.vertex import build_vertex_client, call_with_retry, image_to_vertex_part

SUPPORTED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


class VisionDetectionItem(BaseModel):
    """Structured Gemini output item for one detected visual zone."""

    label: str = Field(..., description="Short concrete label of the visual zone or subject.")
    box_2d: list[int] = Field(
        ...,
        min_length=4,
        max_length=4,
        description="Bounding box [ymin, xmin, ymax, xmax] normalized to integers in 0..1000.",
    )
    confidence: float = Field(
        default=0.9,
        ge=0.0,
        le=1.0,
        description="Confidence score between 0.0 and 1.0.",
    )


class VisionDetectionResponse(BaseModel):
    """Structured JSON container returned by Vertex AI Gemini Vision."""

    detections: list[VisionDetectionItem] = Field(default_factory=list)


DetectorFn = Callable[[Image.Image, FilterSpec], list[CandidateBox]]


def build_extraction_prompt(spec: FilterSpec) -> str:
    """Build a mode-aware prompt instructing Gemini to return plastic/semantic box_2d zones."""
    if spec.mode is FilterMode.STYLE_FILTER:
        mode_guidance = (
            "We are curating a multi-scale dataset for a visual STYLE LoRA. "
            "Detect distinct compositional regions, focal subjects, and rich stylistic "
            "detail areas (textures, silhouettes, motifs, portraits, objects) that can stand "
            "alone as clean training crops."
        )
    else:
        mode_guidance = (
            "We are curating a dataset for a CONCEPT LoRA. "
            "Detect the primary target concept instances, clean medium shots, and diagnostic "
            "close-up details of the target subject."
        )

    extra_focus = (
        f"\nAdditional filter guidance: {spec.extraction.focus_prompt.strip()}"
        if spec.extraction.focus_prompt.strip()
        else ""
    )
    max_boxes = max(2, spec.extraction.max_crops_per_image + 2)
    return (
        f"{mode_guidance}{extra_focus}\n\n"
        f"Return up to {max_boxes} non-trivial bounding boxes.\n"
        "Strict coordinate rules:\n"
        "- `box_2d` MUST be [ymin, xmin, ymax, xmax] with integers in [0, 1000].\n"
        "- Avoid tiny noisy fragments (< 15% of image width/height) and avoid repeating the "
        "exact entire frame [0, 0, 1000, 1000] unless no smaller region exists.\n"
        "- Use concise lowercase English labels describing only the concrete visual region."
    )


def _parse_response_candidates(response: types.GenerateContentResponse) -> list[CandidateBox]:
    parsed_obj = getattr(response, "parsed", None)
    if isinstance(parsed_obj, VisionDetectionResponse):
        items = parsed_obj.detections
    else:
        raw_text = (response.text or "").strip()
        if not raw_text:
            return []
        data = json.loads(raw_text)
        items = VisionDetectionResponse.model_validate(data).detections

    candidates: list[CandidateBox] = []
    for item in items:
        try:
            box = BoundingBox2D.from_gemini_box([int(v) for v in item.box_2d])
        except ValueError:
            continue
        candidates.append(
            CandidateBox(
                box_2d=box,
                label=item.label.strip()[:80],
                confidence=float(item.confidence),
            )
        )
    return candidates


def make_vertex_detector(spec: FilterSpec, project_id: str | None = None) -> DetectorFn:
    """Create a live Vertex AI Gemini Vision detector bound to ADC credentials."""
    client = build_vertex_client(location=spec.extraction.vertex_location, project_id=project_id)
    prompt = build_extraction_prompt(spec)
    config = types.GenerateContentConfig(
        response_mime_type="application/json",
        response_schema=VisionDetectionResponse,
        temperature=0.1,
    )

    def _detect(image: Image.Image, current_spec: FilterSpec) -> list[CandidateBox]:
        part = image_to_vertex_part(image)
        response = call_with_retry(
            lambda: client.models.generate_content(
                model=current_spec.extraction.model,
                contents=[part, prompt],
                config=config,
            )
        )
        return _parse_response_candidates(response)

    return _detect


def sync_gcs_raw_images(gcs_uri: str, local_cache_dir: Path) -> Path:
    """Download raw images from a gs:// URI into a local cache folder via gcloud storage rsync."""
    local_cache_dir.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [
            "gcloud",
            "--quiet",
            "storage",
            "rsync",
            "--recursive",
            gcs_uri.rstrip("/"),
            str(local_cache_dir),
        ],
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    if proc.returncode != 0:
        msg = f"Failed to sync raw images from {gcs_uri}: {proc.stderr.strip()}"
        raise RuntimeError(msg)
    return local_cache_dir


def discover_raw_images(raw_dir: Path) -> list[Path]:
    """Return sorted list of supported image files inside raw_dir."""
    if not raw_dir.is_dir():
        msg = f"Raw images directory does not exist: {raw_dir}"
        raise FileNotFoundError(msg)
    return sorted(
        p
        for p in raw_dir.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
    )


def _slugify_stem(stem: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", stem).strip("_").lower()
    return cleaned or "img"


def _balance_full_and_detail_crops(
    records: list[CropRecord],
    *,
    keep_full_image: bool,
    full_image_ratio: float,
) -> None:
    """Enforce full_image_ratio in-place by capping excess detail crops fairly."""
    if not keep_full_image or full_image_ratio <= 0.0:
        return

    kept_full = [r for r in records if r.kept and r.scale is CropScale.FULL_SHOT]
    kept_details = [r for r in records if r.kept and r.scale is CropScale.DETAIL_CROP]
    if not kept_full or not kept_details:
        return

    if full_image_ratio >= 1.0:
        max_details = 0
    else:
        max_details = math.floor(
            len(kept_full) * (1.0 - full_image_ratio) / full_image_ratio + 1e-9
        )

    if len(kept_details) <= max_details:
        return

    # Prioritize keeping highest-confidence detail crops, spread across images.
    ranked = sorted(
        kept_details,
        key=lambda r: (
            r.confidence if r.confidence is not None else 0.5,
            r.width * r.height,
        ),
        reverse=True,
    )
    to_drop = ranked[max_details:]
    for rec in to_drop:
        rec.kept = False
        rec.drop_reason = f"full_image_ratio_balance(target>={full_image_ratio:.2f})"
        if rec.crop_path:
            crop_file = Path(rec.crop_path)
            if crop_file.exists():
                crop_file.unlink()
            rec.crop_path = None


def run_extraction(
    spec: FilterSpec,
    *,
    base_dir: Path | None = None,
    project_id: str | None = None,
    detector: DetectorFn | None = None,
    max_workers: int = 3,
) -> DatasetManifest:
    """Execute Stage 1 (`extract`): Vertex AI box_2d detection + local Pillow bucketing."""
    root = base_dir if base_dir is not None else Path.cwd()
    run_dir = spec.run_dir(root)
    if spec.raw_images_dir.startswith("gs://"):
        raw_dir = sync_gcs_raw_images(spec.raw_images_dir, run_dir / "raw_cache")
    else:
        raw_path = Path(spec.raw_images_dir)
        raw_dir = raw_path if raw_path.is_absolute() else root / raw_path
    image_paths = discover_raw_images(raw_dir)
    if not image_paths:
        msg = f"No supported images found in {raw_dir}"
        raise ValueError(msg)

    crops_dir = run_dir / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)

    active_detector = detector if detector is not None else make_vertex_detector(spec, project_id)
    blacklist_set = set(spec.audit.blacklist)
    ext_cfg = spec.extraction

    # Incremental disk cache so large runs are resumable and fast on parameter tweaks
    prompt_sig = hashlib.sha1(
        f"{ext_cfg.model}|{ext_cfg.vertex_location}|{build_extraction_prompt(spec)}".encode()
    ).hexdigest()[:12]
    cache_path = run_dir / ".vertex_extract_cache.json"
    cache_data: dict[str, list[dict[str, object]]] = {}
    if detector is None and cache_path.is_file():
        try:
            loaded = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                cache_data = loaded
        except json.JSONDecodeError:
            cache_data = {}

    cache_lock = threading.Lock()
    detections_by_path: dict[Path, list[CandidateBox]] = {}
    if ext_cfg.max_crops_per_image > 0:
        total_imgs = len(image_paths)
        done_count = 0

        def _detect_path(path: Path) -> tuple[Path, list[CandidateBox]]:
            nonlocal done_count
            stat = path.stat()
            ckey = f"{path.name}|{stat.st_size}|{prompt_sig}"
            if detector is None and ckey in cache_data:
                cached = [
                    CandidateBox(
                        box_2d=BoundingBox2D.from_gemini_box(item["box_2d"]),  # type: ignore[arg-type]
                        label=str(item.get("label", "")),
                        confidence=float(item.get("confidence", 0.9)),
                    )
                    for item in cache_data[ckey]
                ]
                with cache_lock:
                    done_count += 1
                return path, cached

            with Image.open(path) as opened:
                im = ImageOps.exif_transpose(opened)
                im.load()
            dets = active_detector(im, spec)
            with cache_lock:
                done_count += 1
                if detector is None:
                    cache_data[ckey] = [
                        {
                            "box_2d": [
                                d.box_2d.ymin,
                                d.box_2d.xmin,
                                d.box_2d.ymax,
                                d.box_2d.xmax,
                            ],
                            "label": d.label,
                            "confidence": d.confidence,
                        }
                        for d in dets
                    ]
                    cache_path.write_text(json.dumps(cache_data, indent=2), encoding="utf-8")
                    if done_count % 10 == 0 or done_count == total_imgs:
                        print(f"  [extract] {done_count}/{total_imgs} images analyzed", flush=True)
            return path, dets

        worker_count = max(1, min(max_workers, len(image_paths)))
        if worker_count == 1 or detector is not None:
            for p in image_paths:
                _, dets = _detect_path(p)
                detections_by_path[p] = dets
        else:
            with ThreadPoolExecutor(max_workers=worker_count) as pool:
                for p, dets in pool.map(_detect_path, image_paths):
                    detections_by_path[p] = dets

    source_records: list[SourceImageRecord] = []
    crop_records: list[CropRecord] = []
    used_ids: set[str] = set()

    def _unique_id(base: str) -> str:
        candidate = base
        suffix = 2
        while candidate in used_ids:
            candidate = f"{base}_{suffix}"
            suffix += 1
        used_ids.add(candidate)
        return candidate

    for img_path in image_paths:
        with Image.open(img_path) as opened:
            image = ImageOps.exif_transpose(opened)
            image.load()

        img_w, img_h = image.size
        source_records.append(
            SourceImageRecord(
                filename=img_path.name,
                path=str(img_path.resolve()),
                width=img_w,
                height=img_h,
            )
        )
        stem = _slugify_stem(img_path.stem)

        # 1) Full-shot crop if requested by spec
        if ext_cfg.keep_full_image:
            full_raw = BoundingBox2D(ymin=0, xmin=0, ymax=1000, xmax=1000)
            px, fitted_box, ratio = fit_box_to_nearest_bucket(
                full_raw, img_w, img_h, ext_cfg.bucket_ratios
            )
            crop_w = px[2] - px[0]
            crop_h = px[3] - px[1]
            crop_id = _unique_id(f"{stem}__full")
            if min(crop_w, crop_h) < ext_cfg.min_resolution:
                crop_records.append(
                    CropRecord(
                        crop_id=crop_id,
                        source_image=img_path.name,
                        scale=CropScale.FULL_SHOT,
                        box_2d=fitted_box,
                        raw_box_2d=full_raw,
                        confidence=1.0,
                        label="full frame",
                        width=crop_w,
                        height=crop_h,
                        bucket_ratio=ratio,
                        kept=False,
                        drop_reason=(
                            f"below_min_resolution({crop_w}x{crop_h}<{ext_cfg.min_resolution})"
                        ),
                        blacklisted=crop_id in blacklist_set,
                    )
                )
            else:
                cropped = image.crop(px)
                if ext_cfg.neutral_background:
                    cropped = apply_neutral_background(cropped, ext_cfg.neutral_background_color)
                else:
                    cropped = cropped.convert("RGB")
                out_file = crops_dir / f"{crop_id}.png"
                cropped.save(out_file, format="PNG")
                crop_records.append(
                    CropRecord(
                        crop_id=crop_id,
                        source_image=img_path.name,
                        scale=CropScale.FULL_SHOT,
                        box_2d=fitted_box,
                        raw_box_2d=full_raw,
                        confidence=1.0,
                        label="full frame",
                        crop_path=str(out_file.resolve()),
                        width=crop_w,
                        height=crop_h,
                        bucket_ratio=ratio,
                        kept=True,
                        blacklisted=crop_id in blacklist_set,
                    )
                )

        # 2) Multi-scale detail crops from Vertex AI detections
        if ext_cfg.max_crops_per_image == 0:
            continue

        detections = detections_by_path.get(img_path, [])
        deduped, dropped_iou = deduplicate_candidates_iou(
            detections,
            ext_cfg.iou_dedup_threshold,
            drop_near_full_frame=ext_cfg.keep_full_image,
        )

        # Record IoU-dropped candidates so the audit HTML visualizes why they were filtered
        for idx, (cand, reason) in enumerate(dropped_iou, start=1):
            px, fitted_box, ratio = fit_box_to_nearest_bucket(
                cand.box_2d, img_w, img_h, ext_cfg.bucket_ratios
            )
            crop_id = _unique_id(f"{stem}__drop{idx:02d}")
            crop_records.append(
                CropRecord(
                    crop_id=crop_id,
                    source_image=img_path.name,
                    scale=CropScale.DETAIL_CROP,
                    box_2d=fitted_box,
                    raw_box_2d=cand.box_2d,
                    confidence=cand.confidence,
                    label=cand.label,
                    width=px[2] - px[0],
                    height=px[3] - px[1],
                    bucket_ratio=ratio,
                    kept=False,
                    drop_reason=reason,
                    blacklisted=False,
                )
            )

        kept_for_image = 0
        for idx, cand in enumerate(deduped, start=1):
            px, fitted_box, ratio = fit_box_to_nearest_bucket(
                cand.box_2d, img_w, img_h, ext_cfg.bucket_ratios
            )
            crop_w = px[2] - px[0]
            crop_h = px[3] - px[1]
            crop_id = _unique_id(f"{stem}__d{idx:02d}")

            if min(crop_w, crop_h) < ext_cfg.min_resolution:
                crop_records.append(
                    CropRecord(
                        crop_id=crop_id,
                        source_image=img_path.name,
                        scale=CropScale.DETAIL_CROP,
                        box_2d=fitted_box,
                        raw_box_2d=cand.box_2d,
                        confidence=cand.confidence,
                        label=cand.label,
                        width=crop_w,
                        height=crop_h,
                        bucket_ratio=ratio,
                        kept=False,
                        drop_reason=(
                            f"below_min_resolution({crop_w}x{crop_h}<{ext_cfg.min_resolution})"
                        ),
                        blacklisted=crop_id in blacklist_set,
                    )
                )
                continue

            if kept_for_image >= ext_cfg.max_crops_per_image:
                crop_records.append(
                    CropRecord(
                        crop_id=crop_id,
                        source_image=img_path.name,
                        scale=CropScale.DETAIL_CROP,
                        box_2d=fitted_box,
                        raw_box_2d=cand.box_2d,
                        confidence=cand.confidence,
                        label=cand.label,
                        width=crop_w,
                        height=crop_h,
                        bucket_ratio=ratio,
                        kept=False,
                        drop_reason=f"max_crops_per_image({ext_cfg.max_crops_per_image})",
                        blacklisted=crop_id in blacklist_set,
                    )
                )
                continue

            cropped = image.crop(px)
            if ext_cfg.neutral_background:
                cropped = apply_neutral_background(cropped, ext_cfg.neutral_background_color)
            else:
                cropped = cropped.convert("RGB")
            out_file = crops_dir / f"{crop_id}.png"
            cropped.save(out_file, format="PNG")
            kept_for_image += 1

            crop_records.append(
                CropRecord(
                    crop_id=crop_id,
                    source_image=img_path.name,
                    scale=CropScale.DETAIL_CROP,
                    box_2d=fitted_box,
                    raw_box_2d=cand.box_2d,
                    confidence=cand.confidence,
                    label=cand.label,
                    crop_path=str(out_file.resolve()),
                    width=crop_w,
                    height=crop_h,
                    bucket_ratio=ratio,
                    kept=True,
                    blacklisted=crop_id in blacklist_set,
                )
            )

    _balance_full_and_detail_crops(
        crop_records,
        keep_full_image=ext_cfg.keep_full_image,
        full_image_ratio=ext_cfg.full_image_ratio,
    )

    manifest = DatasetManifest(
        spec_name=spec.name,
        mode=spec.mode,
        trigger_word=spec.trigger_word,
        source_images=source_records,
        crops=crop_records,
    )
    manifest_path = run_dir / "manifest.json"
    manifest_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    return manifest
