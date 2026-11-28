"""Clean ai-toolkit dataset exporter (<crop_id>.png + <crop_id>.txt pairs)."""

from __future__ import annotations

import json
import shutil
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from lora_factory.audit import load_manifest, save_manifest
from lora_factory.schemas import CropScale, FilterSpec


@dataclass(frozen=True)
class ExportReport:
    """Summary of an exported training dataset ready for GCS rsync / ai-toolkit."""

    dataset_dir: Path
    summary_path: Path
    exported_count: int
    skipped_blacklisted: int
    skipped_uncaptioned: int
    full_shot_count: int
    detail_crop_count: int
    bucket_distribution: dict[str, int]


def export_dataset(spec: FilterSpec, *, base_dir: Path | None = None) -> ExportReport:
    """Export active, non-blacklisted captioned crops into a clean ai-toolkit dataset folder.

    Rebuilds `runs/<spec.name>/dataset/` from scratch so stale or newly blacklisted
    crops are physically removed before GCS synchronization (Jalon 3).
    """
    root = base_dir if base_dir is not None else Path.cwd()
    run_dir = spec.run_dir(root)
    manifest = load_manifest(run_dir)

    blacklist_set = set(spec.audit.blacklist)
    for crop in manifest.crops:
        crop.blacklisted = crop.crop_id in blacklist_set
    save_manifest(run_dir, manifest)

    dataset_dir = run_dir / "dataset"
    if dataset_dir.exists():
        shutil.rmtree(dataset_dir)
    dataset_dir.mkdir(parents=True, exist_ok=True)

    exported_count = 0
    skipped_blacklisted = 0
    skipped_uncaptioned = 0
    full_shot_count = 0
    detail_crop_count = 0
    bucket_counts: Counter[str] = Counter()

    for crop in manifest.crops:
        if not crop.kept:
            continue
        if crop.blacklisted:
            skipped_blacklisted += 1
            continue

        cap = manifest.captions.get(crop.crop_id)
        if cap is None or not cap.final_caption.strip():
            skipped_uncaptioned += 1
            continue

        if not crop.crop_path or not Path(crop.crop_path).is_file():
            msg = f"Cannot export missing crop image for {crop.crop_id}: {crop.crop_path}"
            raise FileNotFoundError(msg)

        src_img = Path(crop.crop_path)
        dst_img = dataset_dir / f"{crop.crop_id}{src_img.suffix.lower()}"
        dst_txt = dataset_dir / f"{crop.crop_id}.txt"

        shutil.copy2(src_img, dst_img)
        dst_txt.write_text(cap.final_caption.strip() + "\n", encoding="utf-8")

        exported_count += 1
        bucket_counts[crop.bucket_ratio] += 1
        if crop.scale is CropScale.FULL_SHOT:
            full_shot_count += 1
        else:
            detail_crop_count += 1

    if exported_count == 0:
        msg = (
            f"Export produced 0 samples in {dataset_dir}. "
            "Run `lora-factory caption` first or verify your blacklist."
        )
        raise ValueError(msg)

    # Verify strict 1-to-1 image/caption pairing invariant
    img_stems = {p.stem for p in dataset_dir.iterdir() if p.suffix.lower() != ".txt"}
    txt_stems = {p.stem for p in dataset_dir.iterdir() if p.suffix.lower() == ".txt"}
    if img_stems != txt_stems or len(img_stems) != exported_count:
        msg = f"Dataset pairing integrity check failed in {dataset_dir}"
        raise RuntimeError(msg)

    summary_payload = {
        "schema_version": "2.0",
        "spec_name": spec.name,
        "mode": spec.mode.value,
        "trigger_word": spec.trigger_word,
        "dataset_dir": str(dataset_dir.resolve()),
        "exported_count": exported_count,
        "full_shot_count": full_shot_count,
        "detail_crop_count": detail_crop_count,
        "skipped_blacklisted": skipped_blacklisted,
        "skipped_uncaptioned": skipped_uncaptioned,
        "bucket_distribution": dict(sorted(bucket_counts.items())),
        "flagged_leaks_count": sum(1 for s in manifest.token_stats if s.flagged_leak),
        "purged_leaks_count": sum(1 for s in manifest.token_stats if s.purged),
    }
    summary_path = run_dir / "dataset_summary.json"
    summary_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    return ExportReport(
        dataset_dir=dataset_dir,
        summary_path=summary_path,
        exported_count=exported_count,
        skipped_blacklisted=skipped_blacklisted,
        skipped_uncaptioned=skipped_uncaptioned,
        full_shot_count=full_shot_count,
        detail_crop_count=detail_crop_count,
        bucket_distribution=dict(sorted(bucket_counts.items())),
    )
