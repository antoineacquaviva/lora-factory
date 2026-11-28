"""End-to-end offline tests for Stage 1 extraction, bucketing, and static HTML audit."""

from __future__ import annotations

import time
from pathlib import Path

import yaml
from PIL import Image, ImageDraw
from typer.testing import CliRunner

from lora_factory.audit import generate_audit_report
from lora_factory.cli import app
from lora_factory.extract import run_extraction
from lora_factory.geometry import CandidateBox
from lora_factory.schemas import BoundingBox2D, CropScale, FilterSpec, load_spec


def _make_sample_image(path: Path, size: tuple[int, int] = (1400, 1050)) -> None:
    img = Image.new("RGB", size, (240, 236, 224))
    draw = ImageDraw.Draw(img)
    draw.rectangle((120, 120, 680, 720), fill=(35, 70, 50))
    draw.ellipse((740, 180, 1280, 860), fill=(120, 45, 40))
    img.save(path, format="PNG")


def test_extraction_bucketing_balance_and_fast_blacklist_reaudit(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    _make_sample_image(raw_dir / "plate_01.png")
    _make_sample_image(raw_dir / "plate_02.png")

    spec = FilterSpec.model_validate(
        {
            "name": "botanical_test",
            "mode": "style_filter",
            "trigger_word": "bot_v2",
            "raw_images_dir": str(raw_dir),
            "work_dir": str(tmp_path / "runs"),
            "extraction": {
                "min_resolution": 384,
                "iou_dedup_threshold": 0.65,
                "max_crops_per_image": 3,
                "keep_full_image": True,
                "full_image_ratio": 0.40,
                "bucket_ratios": ["1:1", "4:3", "3:4"],
                "neutral_background": True,
                "neutral_background_color": "#FFFFFF",
            },
        }
    )

    def fake_detector(_image: Image.Image, _spec: FilterSpec) -> list[CandidateBox]:
        return [
            # Distinct large subject left
            CandidateBox(BoundingBox2D(ymin=100, xmin=80, ymax=720, xmax=500), "fern", 0.96),
            # Overlapping duplicate of fern (should be dropped by IoU)
            CandidateBox(BoundingBox2D(ymin=110, xmin=85, ymax=715, xmax=495), "fern_dup", 0.70),
            # Distinct large subject right
            CandidateBox(BoundingBox2D(ymin=150, xmin=520, ymax=840, xmax=930), "flower", 0.92),
            # Tiny box below min_resolution (should be dropped)
            CandidateBox(BoundingBox2D(ymin=850, xmin=850, ymax=950, xmax=950), "tiny", 0.88),
        ]

    manifest = run_extraction(spec, base_dir=tmp_path, detector=fake_detector)

    assert len(manifest.source_images) == 2
    kept = [c for c in manifest.crops if c.kept]
    kept_full = [c for c in kept if c.scale is CropScale.FULL_SHOT]
    kept_detail = [c for c in kept if c.scale is CropScale.DETAIL_CROP]

    # With 2 full shots and full_image_ratio=0.40 -> max_details = floor(2 * 0.6 / 0.4) = 3
    assert len(kept_full) == 2
    assert len(kept_detail) == 3
    assert len(kept_full) / len(kept) >= 0.40

    drop_reasons = [c.drop_reason or "" for c in manifest.crops if not c.kept]
    assert any("iou_duplicate" in r for r in drop_reasons)
    assert any("below_min_resolution" in r for r in drop_reasons)
    assert any("full_image_ratio_balance" in r for r in drop_reasons)

    # Every kept crop must exist on disk and match declared width/height
    for crop in kept:
        assert crop.crop_path is not None
        crop_file = Path(crop.crop_path)
        assert crop_file.is_file()
        with Image.open(crop_file) as im:
            assert im.size == (crop.width, crop.height)

    # First static HTML audit
    report_path, manifest_after = generate_audit_report(spec, base_dir=tmp_path)
    assert report_path.is_file()
    html_text = report_path.read_text(encoding="utf-8")
    assert "botanical_test" in html_text
    assert "<svg" in html_text
    assert "plate_01.png" in html_text
    assert all(not c.blacklisted for c in manifest_after.crops)

    # Add one crop_id to YAML blacklist and verify <1s re-audit via CLI
    target_bl = kept_detail[0].crop_id
    spec_yaml = tmp_path / "botanical_test.yaml"
    spec_dict = spec.model_dump(mode="json")
    spec_dict["audit"]["blacklist"] = [target_bl]
    spec_yaml.write_text(yaml.safe_dump(spec_dict, sort_keys=False), encoding="utf-8")

    # Reload via load_spec + invoke CLI `audit` and time it
    reloaded = load_spec(spec_yaml)
    assert reloaded.audit.blacklist == [target_bl]

    runner = CliRunner()
    t0 = time.perf_counter()
    res = runner.invoke(app, ["audit", str(spec_yaml)])
    elapsed = time.perf_counter() - t0
    assert res.exit_code == 0, res.output
    assert "blacklisted: 1" in res.stdout
    assert elapsed < 1.0

    updated_html = report_path.read_text(encoding="utf-8")
    assert "status-blacklisted" in updated_html
    assert f'- "{target_bl}"' in updated_html
