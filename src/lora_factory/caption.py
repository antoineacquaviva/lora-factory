"""Differential smart tagging (style_filter vs concept_pack) and statistical anti-leak engine."""

from __future__ import annotations

import hashlib
import json
import re
import threading
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from google.genai import types
from PIL import Image
from pydantic import BaseModel, Field

from lora_factory.audit import load_manifest, save_manifest
from lora_factory.dataset import ExportReport, export_dataset
from lora_factory.schemas import (
    CaptionRecord,
    CropRecord,
    CropScale,
    DatasetManifest,
    FilterMode,
    FilterSpec,
    TokenStat,
)
from lora_factory.vertex import build_vertex_client, call_with_retry, image_to_vertex_part

FULL_SCALE_TAGS = ("full shot",)
DETAIL_SCALE_TAGS = ("detail crop", "close-up")
ALL_SCALE_TAGS = frozenset((*FULL_SCALE_TAGS, *DETAIL_SCALE_TAGS))


class CaptionLLMResponse(BaseModel):
    """Structured JSON tag list returned by Vertex AI Gemini Vision."""

    tags: list[str] = Field(
        default_factory=list,
        description="Concise lowercase English visual tags (1-4 words each), no trigger word.",
    )


CaptionerFn = Callable[[Image.Image, CropRecord, FilterSpec], list[str]]


def build_caption_prompt(spec: FilterSpec, crop: CropRecord) -> str:
    """Build differential captioning prompt tailored to FilterMode and CropScale."""
    scale_hint = (
        "This crop is a FULL composition (`full shot`)."
        if crop.scale is CropScale.FULL_SHOT
        else "This crop is a tight detail (`detail crop, close-up`)."
    )

    if spec.mode is FilterMode.STYLE_FILTER:
        mode_rules = (
            "MODE: STYLE FILTER (differential captioning).\n"
            "STRICT PROHIBITION: Do NOT mention or describe the artistic style, graphic medium, "
            "rendering technique, linework, brushstroke, hatching, grain, paper texture, "
            "printmaking method, or dominant stylistic color palette. All stylistic qualities "
            "MUST be absorbed exclusively by the LoRA trigger word.\n"
            "ONLY tag: concrete visible subjects, objects, poses/actions, spatial layout, "
            "and factual composition."
        )
    else:
        mode_rules = (
            "MODE: CONCEPT PACK (differential captioning).\n"
            "To isolate the target concept cleanly inside the LoRA trigger word, you MUST "
            "explicitly describe the surrounding environment, background decor, artistic style, "
            "medium, lighting, camera angle, and color palette.\n"
            "Refer to the primary subject concisely by its generic class without inventing "
            "proper names or repeating the trigger word."
        )

    forbidden_block = ""
    if spec.captioning.forbidden_terms:
        joined = ", ".join(spec.captioning.forbidden_terms)
        forbidden_block = f"\nFORBIDDEN VOCABULARY (never output these terms): {joined}\n"

    desc_block = (
        f"\nFilter context: {spec.description.strip()}\n" if spec.description.strip() else ""
    )
    label_block = f"\nDetected region hint: {crop.label}\n" if crop.label.strip() else ""

    return (
        f"{mode_rules}\n"
        f"{scale_hint}{desc_block}{label_block}{forbidden_block}\n"
        "Output rules:\n"
        f"- Return between 4 and {min(16, spec.captioning.max_tokens_per_caption)} concise "
        "lowercase English tags (1 to 4 words per tag).\n"
        f"- Never include the trigger word '{spec.trigger_word}'.\n"
        "- Do not include scale labels like 'full shot', 'detail crop', or 'close-up' "
        "(they are added programmatically).\n"
        "- Avoid vague filler words ('nice', 'beautiful', 'artwork', 'image', 'picture')."
    )


def _parse_caption_response(response: types.GenerateContentResponse) -> list[str]:
    parsed_obj = getattr(response, "parsed", None)
    if isinstance(parsed_obj, CaptionLLMResponse):
        return list(parsed_obj.tags)
    raw_text = (response.text or "").strip()
    if not raw_text:
        return []
    data = json.loads(raw_text)
    return list(CaptionLLMResponse.model_validate(data).tags)


def make_vertex_captioner(spec: FilterSpec, project_id: str | None = None) -> CaptionerFn:
    """Create a live Vertex AI Gemini Vision captioner bound to ADC credentials."""
    client = build_vertex_client(location=spec.captioning.vertex_location, project_id=project_id)
    config = types.GenerateContentConfig(
        response_mime_type="application/json",
        response_schema=CaptionLLMResponse,
        temperature=0.15,
    )

    def _caption(image: Image.Image, crop: CropRecord, current_spec: FilterSpec) -> list[str]:
        part = image_to_vertex_part(image, max_edge=1024)
        prompt = build_caption_prompt(current_spec, crop)
        response = call_with_retry(
            lambda: client.models.generate_content(
                model=current_spec.captioning.model,
                contents=[part, prompt],
                config=config,
            )
        )
        return _parse_caption_response(response)

    return _caption


def normalize_tags(raw_tags: list[str], trigger_word: str, max_tags: int) -> list[str]:
    """Split, lowercase, strip punctuation, remove trigger duplicates, and cap tag count."""
    trigger_low = trigger_word.strip().lower()
    seen: set[str] = set()
    cleaned: list[str] = []

    for item in raw_tags:
        for piece in item.split(","):
            tag = re.sub(r"\s+", " ", piece).strip(" .;:!?\"'`-_").lower()
            if not tag or tag == trigger_low:
                continue
            if tag in seen:
                continue
            seen.add(tag)
            cleaned.append(tag)
            if len(cleaned) >= max_tags:
                return cleaned
    return cleaned


def filter_forbidden_terms(
    tags: list[str],
    forbidden_terms: list[str],
) -> tuple[list[str], list[str]]:
    """Remove tags matching any configured forbidden term on word boundaries."""
    if not forbidden_terms:
        return list(tags), []

    patterns = [
        re.compile(rf"\b{re.escape(term.strip().lower())}\b", re.IGNORECASE)
        for term in forbidden_terms
        if term.strip()
    ]
    kept: list[str] = []
    purged: list[str] = []
    for tag in tags:
        if any(pat.search(tag) for pat in patterns):
            purged.append(tag)
        else:
            kept.append(tag)
    return kept, purged


def enforce_scale_tags(tags: list[str], scale: CropScale, *, required: bool) -> list[str]:
    """Normalize scale tags so FULL_SHOT and DETAIL_CROP carry exact non-conflicting markers."""
    base = [t for t in tags if t not in ALL_SCALE_TAGS]
    if not required:
        return base
    scale_markers = FULL_SCALE_TAGS if scale is CropScale.FULL_SHOT else DETAIL_SCALE_TAGS
    return [*base, *scale_markers]


def audit_and_purge_leaks(
    crop_tags: dict[str, list[str]],
    crop_scales: dict[str, CropScale],
    forbidden_purged: dict[str, list[str]],
    spec: FilterSpec,
) -> tuple[dict[str, CaptionRecord], list[TokenStat]]:
    """Compute corpus document frequency per tag and flag/purge anti-leak offenders.

    A tag is flagged as a systemic leak when:
    - It is NOT protected (trigger_word or programmatic scale markers);
    - It repeats across multiple samples (document_count >= 2);
    - Its document frequency strictly exceeds `leak_frequency_threshold`.
    """
    total_docs = len(crop_tags)
    if total_docs == 0:
        return {}, []

    protected = {spec.trigger_word.strip().lower()}
    if spec.captioning.required_scale_tags:
        protected.update(ALL_SCALE_TAGS)

    doc_counts: Counter[str] = Counter()
    for tags in crop_tags.values():
        for unique_tag in set(tags):
            if unique_tag not in protected:
                doc_counts[unique_tag] += 1

    threshold = spec.captioning.leak_frequency_threshold
    auto_purge = spec.captioning.auto_purge_leaks
    leaked_tokens: set[str] = set()
    token_stats: list[TokenStat] = []

    for token, count in sorted(doc_counts.items(), key=lambda kv: (-kv[1], kv[0])):
        freq = count / total_docs
        is_leak = count >= 2 and freq > threshold
        is_purged = is_leak and auto_purge
        if is_leak:
            leaked_tokens.add(token)
        token_stats.append(
            TokenStat(
                token=token,
                document_count=count,
                document_frequency=round(freq, 4),
                flagged_leak=is_leak,
                purged=is_purged,
            )
        )

    records: dict[str, CaptionRecord] = {}
    for crop_id, raw_tags in crop_tags.items():
        purged = list(forbidden_purged.get(crop_id, []))
        retained: list[str] = []
        for tag in raw_tags:
            if auto_purge and tag in leaked_tokens:
                purged.append(tag)
            else:
                retained.append(tag)

        # Deduplicate purged list while keeping order
        dedup_purged = list(dict.fromkeys(purged))
        final_tags = enforce_scale_tags(
            retained,
            crop_scales[crop_id],
            required=spec.captioning.required_scale_tags,
        )
        caption_parts = [spec.trigger_word, *final_tags]
        records[crop_id] = CaptionRecord(
            crop_id=crop_id,
            raw_tags=raw_tags,
            purged_tags=dedup_purged,
            final_caption=", ".join(caption_parts),
        )

    return records, token_stats


def run_captioning(
    spec: FilterSpec,
    *,
    base_dir: Path | None = None,
    project_id: str | None = None,
    captioner: CaptionerFn | None = None,
    export: bool = True,
    max_workers: int = 3,
) -> tuple[DatasetManifest, ExportReport | None]:
    """Execute Stage 2 (`caption`): differential Vertex AI tagging, anti-leak audit, and export."""
    root = base_dir if base_dir is not None else Path.cwd()
    run_dir = spec.run_dir(root)
    manifest = load_manifest(run_dir)

    blacklist_set = set(spec.audit.blacklist)
    for crop in manifest.crops:
        crop.blacklisted = crop.crop_id in blacklist_set

    active_crops = [c for c in manifest.crops if c.kept and not c.blacklisted]
    if not active_crops:
        msg = f"No active (non-blacklisted) crops available to caption in {run_dir}."
        raise ValueError(msg)

    active_captioner = (
        captioner if captioner is not None else make_vertex_captioner(spec, project_id)
    )

    for crop in active_crops:
        if not crop.crop_path or not Path(crop.crop_path).is_file():
            msg = f"Missing crop file on disk for {crop.crop_id}: {crop.crop_path}"
            raise FileNotFoundError(msg)

    cap_cfg = spec.captioning
    cfg_sig = hashlib.sha1(
        f"{cap_cfg.model}|{cap_cfg.vertex_location}|{spec.mode.value}|{spec.description}|"
        f"{','.join(cap_cfg.forbidden_terms)}".encode()
    ).hexdigest()[:12]
    cache_path = run_dir / ".vertex_caption_cache.json"
    cache_data: dict[str, list[str]] = {}
    if captioner is None and cache_path.is_file():
        try:
            loaded = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                cache_data = loaded
        except json.JSONDecodeError:
            cache_data = {}

    cache_lock = threading.Lock()
    total_crops = len(active_crops)
    done_count = 0

    def _caption_one(crop: CropRecord) -> tuple[str, list[str]]:
        nonlocal done_count
        assert crop.crop_path is not None
        crop_file = Path(crop.crop_path)
        ckey = f"{crop.crop_id}|{crop_file.stat().st_size}|{cfg_sig}"
        if captioner is None and ckey in cache_data:
            with cache_lock:
                done_count += 1
            return crop.crop_id, list(cache_data[ckey])

        with Image.open(crop_file) as opened:
            opened.load()
            model_tags = active_captioner(opened, crop, spec)

        with cache_lock:
            done_count += 1
            if captioner is None:
                cache_data[ckey] = list(model_tags)
                cache_path.write_text(json.dumps(cache_data, indent=2), encoding="utf-8")
                if done_count % 15 == 0 or done_count == total_crops:
                    print(f"  [caption] {done_count}/{total_crops} crops tagged", flush=True)
        return crop.crop_id, model_tags

    raw_model_tags: dict[str, list[str]] = {}
    worker_count = max(1, min(max_workers, len(active_crops)))
    if worker_count == 1 or captioner is not None:
        for crop in active_crops:
            cid, tags = _caption_one(crop)
            raw_model_tags[cid] = tags
    else:
        with ThreadPoolExecutor(max_workers=worker_count) as pool:
            for cid, tags in pool.map(_caption_one, active_crops):
                raw_model_tags[cid] = tags

    raw_by_crop: dict[str, list[str]] = {}
    scales_by_crop: dict[str, CropScale] = {}
    forbidden_purged: dict[str, list[str]] = {}

    for crop in active_crops:
        model_tags = raw_model_tags[crop.crop_id]
        normalized = normalize_tags(
            model_tags,
            trigger_word=spec.trigger_word,
            max_tags=spec.captioning.max_tokens_per_caption,
        )
        clean_tags, fb_purged = filter_forbidden_terms(normalized, spec.captioning.forbidden_terms)
        # Strip any scale tags emitted by the LLM before corpus frequency counting
        clean_no_scale = [t for t in clean_tags if t not in ALL_SCALE_TAGS]

        raw_by_crop[crop.crop_id] = clean_no_scale
        scales_by_crop[crop.crop_id] = crop.scale
        forbidden_purged[crop.crop_id] = fb_purged

    caption_records, token_stats = audit_and_purge_leaks(
        raw_by_crop,
        scales_by_crop,
        forbidden_purged,
        spec,
    )

    manifest.captions = caption_records
    manifest.token_stats = token_stats
    save_manifest(run_dir, manifest)

    # Persist standalone JSON anti-leak report for inspection / CI traceability
    audit_summary = {
        "spec_name": spec.name,
        "mode": spec.mode.value,
        "trigger_word": spec.trigger_word,
        "captioned_crops": len(caption_records),
        "leak_frequency_threshold": spec.captioning.leak_frequency_threshold,
        "auto_purge_leaks": spec.captioning.auto_purge_leaks,
        "flagged_leaks": [s.model_dump() for s in token_stats if s.flagged_leak],
        "top_tokens": [s.model_dump() for s in token_stats[:30]],
    }
    (run_dir / "caption_audit.json").write_text(
        json.dumps(audit_summary, indent=2),
        encoding="utf-8",
    )

    export_report = export_dataset(spec, base_dir=root) if export else None
    return manifest, export_report
