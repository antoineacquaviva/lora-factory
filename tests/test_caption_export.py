"""Offline unit tests for Stage 2 differential smart tagging, anti-leak audit, and export."""

from __future__ import annotations

import json
from pathlib import Path

import yaml
from PIL import Image, ImageDraw
from typer.testing import CliRunner

from lora_factory.audit import generate_audit_report
from lora_factory.caption import (
    audit_and_purge_leaks,
    build_caption_prompt,
    enforce_scale_tags,
    filter_forbidden_terms,
    normalize_tags,
    run_captioning,
)
from lora_factory.cli import app
from lora_factory.dataset import export_dataset
from lora_factory.extract import run_extraction
from lora_factory.geometry import CandidateBox
from lora_factory.schemas import BoundingBox2D, CropRecord, CropScale, FilterSpec, load_spec


def _make_plate(path: Path, accent: tuple[int, int, int]) -> None:
    img = Image.new("RGB", (1200, 900), (242, 238, 226))
    draw = ImageDraw.Draw(img)
    draw.rectangle((100, 100, 560, 760), fill=accent)
    draw.ellipse((620, 140, 1100, 780), fill=(40, 45, 50))
    img.save(path, format="PNG")


def test_differential_prompts_contrast_style_filter_and_concept_pack() -> None:
    dummy_crop = CropRecord(
        crop_id="img__d01",
        source_image="img.png",
        scale=CropScale.DETAIL_CROP,
        box_2d=BoundingBox2D(ymin=100, xmin=100, ymax=800, xmax=800),
        label="owl",
        width=600,
        height=600,
        bucket_ratio="1:1",
    )
    style_spec = FilterSpec.model_validate(
        {
            "name": "s_filter",
            "mode": "style_filter",
            "trigger_word": "lino_v2",
            "raw_images_dir": "raw",
            "captioning": {"forbidden_terms": ["linocut", "monochrome"]},
        }
    )
    concept_spec = FilterSpec.model_validate(
        {
            "name": "c_pack",
            "mode": "concept_pack",
            "trigger_word": "totem_v2",
            "raw_images_dir": "raw",
        }
    )

    p_style = build_caption_prompt(style_spec, dummy_crop)
    p_concept = build_caption_prompt(concept_spec, dummy_crop)

    assert "STYLE FILTER" in p_style
    assert "Do NOT mention or describe the artistic style" in p_style
    assert "linocut, monochrome" in p_style
    assert "CONCEPT PACK" in p_concept
    assert "explicitly describe the surrounding environment" in p_concept


def test_normalize_forbidden_word_boundaries_and_scale_tags() -> None:
    raw = ["lino_v2", "Black Ink, pink lotus", "  oak tree! ", "oak tree", "ink wash", "full shot"]
    norm = normalize_tags(raw, trigger_word="lino_v2", max_tags=20)
    assert norm == ["black ink", "pink lotus", "oak tree", "ink wash", "full shot"]

    clean, purged = filter_forbidden_terms(norm, forbidden_terms=["ink"])
    # Word-boundary check: "black ink" and "ink wash" purged, "pink lotus" preserved!
    assert purged == ["black ink", "ink wash"]
    assert clean == ["pink lotus", "oak tree", "full shot"]

    # Detail crop replaces conflicting "full shot" with "detail crop, close-up"
    detail_tags = enforce_scale_tags(clean, CropScale.DETAIL_CROP, required=True)
    assert detail_tags == ["pink lotus", "oak tree", "detail crop", "close-up"]

    full_tags = enforce_scale_tags(detail_tags, CropScale.FULL_SHOT, required=True)
    assert full_tags == ["pink lotus", "oak tree", "full shot"]


def test_anti_leak_engine_purges_above_threshold_and_respects_edge_cases() -> None:
    spec = FilterSpec.model_validate(
        {
            "name": "leak_check",
            "mode": "style_filter",
            "trigger_word": "my_trig",
            "raw_images_dir": "raw",
            "captioning": {"leak_frequency_threshold": 0.35, "auto_purge_leaks": True},
        }
    )
    crop_tags = {
        "c1": ["wooden cabin", "heavy crosshatching", "pine tree"],
        "c2": ["stone bridge", "heavy crosshatching", "river"],
        "c3": ["wild fern", "heavy crosshatching", "mossy rock"],
        "c4": ["lantern", "cobblestone path"],
    }
    scales = {
        "c1": CropScale.FULL_SHOT,
        "c2": CropScale.FULL_SHOT,
        "c3": CropScale.DETAIL_CROP,
        "c4": CropScale.DETAIL_CROP,
    }
    records, stats = audit_and_purge_leaks(crop_tags, scales, {}, spec)
    stat_map = {s.token: s for s in stats}

    # "heavy crosshatching" appears in 3/4 = 75% > 35% -> flagged & purged
    assert stat_map["heavy crosshatching"].flagged_leak is True
    assert stat_map["heavy crosshatching"].purged is True
    assert stat_map["wooden cabin"].flagged_leak is False

    assert "heavy crosshatching" not in records["c1"].final_caption
    assert "heavy crosshatching" in records["c1"].purged_tags
    assert records["c1"].final_caption == "my_trig, wooden cabin, pine tree, full shot"
    assert records["c3"].final_caption == "my_trig, wild fern, mossy rock, detail crop, close-up"

    # When auto_purge_leaks=False, leaks are flagged but kept in final_caption
    spec_warn = spec.model_copy(
        update={"captioning": spec.captioning.model_copy(update={"auto_purge_leaks": False})}
    )
    records_warn, stats_warn = audit_and_purge_leaks(crop_tags, scales, {}, spec_warn)
    warn_map = {s.token: s for s in stats_warn}
    assert warn_map["heavy crosshatching"].flagged_leak is True
    assert warn_map["heavy crosshatching"].purged is False
    assert "heavy crosshatching" in records_warn["c1"].final_caption

    # Small corpus edge case (N=2): singleton (1/2=50%) is NOT purged, 2/2=100% IS purged
    small_tags = {"a": ["unique owl", "parasitic grain"], "b": ["unique fox", "parasitic grain"]}
    small_scales = {"a": CropScale.FULL_SHOT, "b": CropScale.DETAIL_CROP}
    small_recs, small_stats = audit_and_purge_leaks(small_tags, small_scales, {}, spec)
    small_map = {s.token: s for s in small_stats}
    assert small_map["unique owl"].flagged_leak is False
    assert small_map["parasitic grain"].flagged_leak is True
    assert "unique owl" in small_recs["a"].final_caption
    assert "parasitic grain" not in small_recs["a"].final_caption


def test_end_to_end_extract_caption_export_blacklist_and_audit(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    _make_plate(raw_dir / "img_01.png", (40, 120, 70))
    _make_plate(raw_dir / "img_02.png", (150, 60, 50))

    spec = FilterSpec.model_validate(
        {
            "name": "e2e_style",
            "mode": "style_filter",
            "trigger_word": "e2e_trig",
            "raw_images_dir": str(raw_dir),
            "work_dir": str(tmp_path / "runs"),
            "extraction": {
                "min_resolution": 300,
                "max_crops_per_image": 2,
                "keep_full_image": True,
                "full_image_ratio": 0.4,
                "bucket_ratios": ["1:1", "4:3", "3:4"],
            },
            "captioning": {
                "leak_frequency_threshold": 0.35,
                "auto_purge_leaks": True,
                "forbidden_terms": ["woodcut"],
            },
        }
    )

    def fake_detector(_im: Image.Image, _sp: FilterSpec) -> list[CandidateBox]:
        return [
            CandidateBox(BoundingBox2D(ymin=100, xmin=80, ymax=850, xmax=520), "left", 0.95),
            CandidateBox(BoundingBox2D(ymin=120, xmin=520, ymax=860, xmax=930), "right", 0.90),
        ]

    run_extraction(spec, base_dir=tmp_path, detector=fake_detector)

    tag_bank = {
        "img_01__full": ["woodcut style", "red barn", "grainy backdrop", "field"],
        "img_01__d01": ["pine branch", "grainy backdrop"],
        "img_01__d02": ["wooden door", "grainy backdrop"],
        "img_02__full": ["sailboat", "grainy backdrop", "calm water"],
        "img_02__d01": ["lighthouse tower", "rocky shore"],
    }

    def fake_captioner(_im: Image.Image, crop: CropRecord, _sp: FilterSpec) -> list[str]:
        return tag_bank.get(crop.crop_id, ["generic object"])

    manifest, report = run_captioning(
        spec, base_dir=tmp_path, captioner=fake_captioner, export=True
    )
    assert report is not None
    assert report.exported_count == 5
    assert report.full_shot_count == 2
    assert report.detail_crop_count == 3

    # Verify ai-toolkit 1-to-1 .png/.txt pairing & anti-leak purge on disk
    dataset_dir = spec.run_dir(tmp_path) / "dataset"
    pngs = sorted(p.stem for p in dataset_dir.glob("*.png"))
    txts = sorted(p.stem for p in dataset_dir.glob("*.txt"))
    assert pngs == txts
    assert len(pngs) == 5

    cap_01 = (dataset_dir / "img_01__full.txt").read_text(encoding="utf-8").strip()
    assert cap_01.startswith("e2e_trig, ")
    assert "woodcut" not in cap_01
    assert "grainy backdrop" not in cap_01
    assert "red barn" in cap_01
    assert cap_01.endswith("full shot")

    # Verify caption_audit.json and audit_report.html display leak stats
    audit_json = json.loads((spec.run_dir(tmp_path) / "caption_audit.json").read_text("utf-8"))
    flagged_tokens = [item["token"] for item in audit_json["flagged_leaks"]]
    assert "grainy backdrop" in flagged_tokens

    html_path, _ = generate_audit_report(spec, base_dir=tmp_path)
    html_text = html_path.read_text(encoding="utf-8")
    assert "grainy backdrop" in html_text
    assert "PURGE" in html_text
    assert "red barn" in html_text

    # Blacklist one crop via YAML and re-export via CLI -> stale files must vanish!
    bl_target = pngs[0]
    spec_yaml = tmp_path / "e2e_style.yaml"
    spec_dict = spec.model_dump(mode="json")
    spec_dict["audit"]["blacklist"] = [bl_target]
    spec_yaml.write_text(yaml.safe_dump(spec_dict, sort_keys=False), encoding="utf-8")

    runner = CliRunner()
    res = runner.invoke(app, ["export", str(spec_yaml)])
    assert res.exit_code == 0, res.output
    assert "pairs:         4" in res.stdout
    assert not (dataset_dir / f"{bl_target}.png").exists()
    assert not (dataset_dir / f"{bl_target}.txt").exists()

    # Also verify direct export_dataset returns exact summary counts
    re_spec = load_spec(spec_yaml)
    rep2 = export_dataset(re_spec, base_dir=tmp_path)
    assert rep2.exported_count == 4
    assert rep2.skipped_blacklisted == 1
    assert len(manifest.captions) == 5
