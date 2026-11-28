"""Pydantic v2 domain contracts and FinOps guardrails for lora-factory v2."""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class FilterMode(StrEnum):
    """Training paradigm controlling differential captioning rules."""

    STYLE_FILTER = "style_filter"
    CONCEPT_PACK = "concept_pack"


class BaseModelTarget(StrEnum):
    """Supported base diffusion architectures."""

    SDXL = "sdxl"
    FLUX = "flux"


class CropScale(StrEnum):
    """Scale classification assigned to each extracted dataset sample."""

    FULL_SHOT = "full_shot"
    DETAIL_CROP = "detail_crop"


class BoundingBox2D(BaseModel):
    """Normalized 2D bounding box in Gemini format [ymin, xmin, ymax, xmax] within 0..1000."""

    model_config = ConfigDict(extra="forbid")

    ymin: int = Field(..., ge=0, le=1000)
    xmin: int = Field(..., ge=0, le=1000)
    ymax: int = Field(..., ge=0, le=1000)
    xmax: int = Field(..., ge=0, le=1000)

    @model_validator(mode="after")
    def _validate_order(self) -> BoundingBox2D:
        if self.ymin >= self.ymax:
            msg = f"ymin ({self.ymin}) must be strictly less than ymax ({self.ymax})"
            raise ValueError(msg)
        if self.xmin >= self.xmax:
            msg = f"xmin ({self.xmin}) must be strictly less than xmax ({self.xmax})"
            raise ValueError(msg)
        return self

    @classmethod
    def from_gemini_box(cls, coords: list[int]) -> BoundingBox2D:
        """Create a BoundingBox2D from Gemini's [ymin, xmin, ymax, xmax] integer list."""
        if len(coords) != 4:
            msg = f"Expected 4 coordinates [ymin, xmin, ymax, xmax], got {len(coords)}"
            raise ValueError(msg)
        return cls(ymin=coords[0], xmin=coords[1], ymax=coords[2], xmax=coords[3])

    def area(self) -> int:
        """Area in normalized [0..1000]^2 coordinate units."""
        return (self.ymax - self.ymin) * (self.xmax - self.xmin)

    def iou(self, other: BoundingBox2D) -> float:
        """Compute Intersection over Union with another BoundingBox2D."""
        inter_ymin = max(self.ymin, other.ymin)
        inter_xmin = max(self.xmin, other.xmin)
        inter_ymax = min(self.ymax, other.ymax)
        inter_xmax = min(self.xmax, other.xmax)
        if inter_ymax <= inter_ymin or inter_xmax <= inter_xmin:
            return 0.0
        inter_area = (inter_ymax - inter_ymin) * (inter_xmax - inter_xmin)
        union_area = self.area() + other.area() - inter_area
        return inter_area / union_area if union_area > 0 else 0.0

    def to_pixels(self, image_width: int, image_height: int) -> tuple[int, int, int, int]:
        """Convert normalized box to Pillow (left, upper, right, lower) pixel coordinates."""
        left = round((self.xmin / 1000.0) * image_width)
        upper = round((self.ymin / 1000.0) * image_height)
        right = round((self.xmax / 1000.0) * image_width)
        lower = round((self.ymax / 1000.0) * image_height)
        return (
            max(0, min(left, image_width - 1)),
            max(0, min(upper, image_height - 1)),
            max(1, min(right, image_width)),
            max(1, min(lower, image_height)),
        )


def _validate_bucket_ratio(ratio: str) -> str:
    parts = ratio.split(":")
    if len(parts) != 2:
        msg = f"Invalid bucket ratio '{ratio}': expected format 'W:H' (e.g. '4:3')"
        raise ValueError(msg)
    try:
        w, h = int(parts[0]), int(parts[1])
    except ValueError as exc:
        msg = f"Invalid bucket ratio '{ratio}': width and height must be positive integers"
        raise ValueError(msg) from exc
    if w <= 0 or h <= 0:
        msg = f"Invalid bucket ratio '{ratio}': width and height must be > 0"
        raise ValueError(msg)
    return f"{w}:{h}"


class ExtractionConfig(BaseModel):
    """Multi-scale Vertex AI visual extraction and local Pillow geometry filtering."""

    model_config = ConfigDict(extra="forbid")

    model: str = Field(default="gemini-3.5-flash", min_length=1)
    vertex_location: str = Field(default="global", min_length=1)
    min_resolution: int = Field(default=512, ge=256, le=2048)
    iou_dedup_threshold: float = Field(default=0.65, gt=0.0, lt=1.0)
    max_crops_per_image: int = Field(default=4, ge=0, le=12)
    keep_full_image: bool = True
    full_image_ratio: float = Field(default=0.35, ge=0.0, le=1.0)
    bucket_ratios: list[str] = Field(
        default_factory=lambda: ["1:1", "4:3", "3:4", "3:2", "2:3", "16:9", "9:16"],
        min_length=1,
    )
    neutral_background: bool = False
    neutral_background_color: str = Field(default="#FFFFFF", pattern=r"^#[0-9A-Fa-f]{6}$")
    focus_prompt: str = ""

    @field_validator("bucket_ratios")
    @classmethod
    def _validate_ratios(cls, ratios: list[str]) -> list[str]:
        normalized = [_validate_bucket_ratio(r) for r in ratios]
        if len(set(normalized)) != len(normalized):
            msg = "bucket_ratios must not contain duplicates"
            raise ValueError(msg)
        return normalized


class CaptionConfig(BaseModel):
    """Differential smart tagging and statistical anti-leak configuration."""

    model_config = ConfigDict(extra="forbid")

    model: str = Field(default="gemini-3.5-flash", min_length=1)
    vertex_location: str = Field(default="global", min_length=1)
    leak_frequency_threshold: float = Field(default=0.35, gt=0.0, le=1.0)
    auto_purge_leaks: bool = True
    forbidden_terms: list[str] = Field(default_factory=list)
    required_scale_tags: bool = True
    max_tokens_per_caption: int = Field(default=40, ge=5, le=150)

    @field_validator("forbidden_terms")
    @classmethod
    def _normalize_forbidden(cls, terms: list[str]) -> list[str]:
        return [t.strip().lower() for t in terms if t.strip()]


class AuditConfig(BaseModel):
    """Serverless static HTML audit board and blacklist exclusion settings."""

    model_config = ConfigDict(extra="forbid")

    output_filename: str = Field(default="audit_report.html", pattern=r"^[A-Za-z0-9._-]+\.html$")
    thumbnail_max_px: int = Field(default=512, ge=128, le=1024)
    blacklist: list[str] = Field(default_factory=list)

    @field_validator("blacklist")
    @classmethod
    def _normalize_blacklist(cls, items: list[str]) -> list[str]:
        return [item.strip() for item in items if item.strip()]


class TrainingConfig(BaseModel):
    """Ephemeral Google Cloud Batch L4 Spot training configuration with FinOps guardrails."""

    model_config = ConfigDict(extra="forbid")

    targets: list[BaseModelTarget] = Field(
        default_factory=lambda: [BaseModelTarget.SDXL],
        min_length=1,
    )
    engine: Literal["ai-toolkit"] = "ai-toolkit"
    provisioning_model: Literal["SPOT"] = "SPOT"
    machine_type: Literal["g2-standard-8"] = "g2-standard-8"
    accelerator_type: Literal["nvidia-l4"] = "nvidia-l4"
    accelerator_count: Literal[1] = 1
    max_run_duration_seconds: int = Field(default=7200, ge=300, le=14400)
    gcp_region: str = Field(default="europe-west4", min_length=1)
    gcs_bucket: str = Field(default="amazonia-sim-runs", min_length=3)
    gcs_prefix: str = Field(default="lora-factory", min_length=1)
    artifact_registry_repo: str = Field(default="lora-factory", min_length=1)
    steps: int = Field(default=1200, ge=10, le=6000)
    learning_rate: float = Field(default=1e-4, gt=0.0, le=1e-2)
    lora_rank: int = Field(default=16, ge=4, le=128)
    lora_alpha: int = Field(default=16, ge=4, le=128)
    sdxl_dtype: Literal["bf16"] = "bf16"
    flux_dtype: Literal["fp8"] = "fp8"
    sample_every: int = Field(default=250, ge=10, le=2000)
    sample_prompts: list[str] = Field(default_factory=list)
    seed: int = Field(default=42, ge=0)

    @field_validator("targets")
    @classmethod
    def _unique_targets(cls, targets: list[BaseModelTarget]) -> list[BaseModelTarget]:
        if len(set(targets)) != len(targets):
            msg = "training.targets must not contain duplicates"
            raise ValueError(msg)
        return targets

    @field_validator("gcs_bucket")
    @classmethod
    def _strip_gs_prefix(cls, value: str) -> str:
        cleaned = value.removeprefix("gs://").strip("/")
        if not cleaned or "/" in cleaned:
            msg = f"Invalid gcs_bucket '{value}': provide a bare bucket name without paths"
            raise ValueError(msg)
        return cleaned


class FilterSpec(BaseModel):
    """Top-level declarative specification for a LoRA filter pipeline."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["2.0"] = "2.0"
    name: str = Field(..., pattern=r"^[a-z0-9][a-z0-9_-]{1,62}$")
    mode: FilterMode
    trigger_word: str = Field(..., min_length=2, max_length=64)
    description: str = ""
    raw_images_dir: str = Field(..., min_length=1)
    work_dir: str = Field(default="runs", min_length=1)
    extraction: ExtractionConfig = Field(default_factory=ExtractionConfig)
    captioning: CaptionConfig = Field(default_factory=CaptionConfig)
    audit: AuditConfig = Field(default_factory=AuditConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)

    @field_validator("trigger_word")
    @classmethod
    def _clean_trigger(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned or "," in cleaned or "\n" in cleaned:
            msg = "trigger_word must be a clean non-empty token without commas or newlines"
            raise ValueError(msg)
        return cleaned

    def run_dir(self, base_dir: Path | None = None) -> Path:
        """Resolved working directory for this filter's generated artifacts."""
        root = base_dir if base_dir is not None else Path.cwd()
        work = Path(self.work_dir)
        base = work if work.is_absolute() else root / work
        return base / self.name


class SourceImageRecord(BaseModel):
    """Metadata for an original raw input image processed during extraction."""

    model_config = ConfigDict(extra="forbid")

    filename: str = Field(..., min_length=1)
    path: str = Field(..., min_length=1)
    width: int = Field(..., ge=1)
    height: int = Field(..., ge=1)


class CropRecord(BaseModel):
    """Metadata for a single candidate or retained crop produced by `extract`."""

    model_config = ConfigDict(extra="forbid")

    crop_id: str = Field(..., min_length=1)
    source_image: str = Field(..., min_length=1)
    scale: CropScale
    box_2d: BoundingBox2D
    raw_box_2d: BoundingBox2D | None = None
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    label: str = ""
    crop_path: str | None = None
    width: int = Field(..., ge=1)
    height: int = Field(..., ge=1)
    bucket_ratio: str = Field(..., min_length=3)
    kept: bool = True
    drop_reason: str | None = None
    blacklisted: bool = False


class CaptionRecord(BaseModel):
    """Differential captioning output for a single retained crop."""

    model_config = ConfigDict(extra="forbid")

    crop_id: str = Field(..., min_length=1)
    raw_tags: list[str] = Field(default_factory=list)
    purged_tags: list[str] = Field(default_factory=list)
    final_caption: str = ""


class TokenStat(BaseModel):
    """Corpus-level frequency statistics for anti-leak auditing."""

    model_config = ConfigDict(extra="forbid")

    token: str = Field(..., min_length=1)
    document_count: int = Field(..., ge=0)
    document_frequency: float = Field(..., ge=0.0, le=1.0)
    flagged_leak: bool = False
    purged: bool = False


class DatasetManifest(BaseModel):
    """Persistent manifest tying together extraction, captioning, and audit state."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["2.0"] = "2.0"
    spec_name: str
    mode: FilterMode
    trigger_word: str
    source_images: list[SourceImageRecord] = Field(default_factory=list)
    crops: list[CropRecord] = Field(default_factory=list)
    captions: dict[str, CaptionRecord] = Field(default_factory=dict)
    token_stats: list[TokenStat] = Field(default_factory=list)


def load_spec(path: Path) -> FilterSpec:
    """Load and validate a YAML FilterSpec file."""
    if not path.exists():
        msg = f"Spec file not found: {path}"
        raise FileNotFoundError(msg)
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        msg = f"Spec file must contain a YAML mapping at root: {path}"
        raise ValueError(msg)
    return FilterSpec.model_validate(raw)
