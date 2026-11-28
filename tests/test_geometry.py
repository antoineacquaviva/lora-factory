"""Deterministic unit tests for local Pillow geometry, bucketing, IoU, and cutouts."""

from __future__ import annotations

import pytest
from PIL import Image, ImageDraw

from lora_factory.geometry import (
    CandidateBox,
    apply_neutral_background,
    deduplicate_candidates_iou,
    fit_box_to_nearest_bucket,
    select_nearest_bucket_ratio,
)
from lora_factory.schemas import BoundingBox2D


def test_select_nearest_bucket_ratio_log_symmetric() -> None:
    buckets = ["1:1", "4:3", "3:4", "16:9", "9:16"]
    assert select_nearest_bucket_ratio(1000, 1000, buckets) == "1:1"
    assert select_nearest_bucket_ratio(1200, 900, buckets) == "4:3"
    assert select_nearest_bucket_ratio(900, 1200, buckets) == "3:4"
    assert select_nearest_bucket_ratio(1920, 1080, buckets) == "16:9"
    assert select_nearest_bucket_ratio(1080, 1920, buckets) == "9:16"


def test_fit_box_to_nearest_bucket_stays_in_bounds_and_matches_ratio() -> None:
    box = BoundingBox2D(ymin=100, xmin=100, ymax=700, xmax=550)
    px, fitted, ratio = fit_box_to_nearest_bucket(box, 1600, 1200, ["1:1", "4:3", "3:4"])
    left, top, right, bottom = px
    assert 0 <= left < right <= 1600
    assert 0 <= top < bottom <= 1200
    assert ratio == "1:1"
    assert abs((right - left) / (bottom - top) - 1.0) < 0.02
    assert fitted.ymin < fitted.ymax
    assert fitted.xmin < fitted.xmax


def test_deduplicate_candidates_iou_keeps_highest_confidence_and_drops_full_frame() -> None:
    candidates = [
        CandidateBox(BoundingBox2D(ymin=100, xmin=100, ymax=600, xmax=600), "obj_low", 0.7),
        CandidateBox(BoundingBox2D(ymin=110, xmin=105, ymax=595, xmax=605), "obj_high", 0.95),
        CandidateBox(BoundingBox2D(ymin=20, xmin=20, ymax=980, xmax=980), "almost_full", 0.99),
        CandidateBox(BoundingBox2D(ymin=650, xmin=650, ymax=950, xmax=950), "distinct", 0.85),
    ]
    kept, dropped = deduplicate_candidates_iou(
        candidates, iou_threshold=0.65, drop_near_full_frame=True
    )
    assert [c.label for c in kept] == ["obj_high", "distinct"]
    reasons = {c.label: reason for c, reason in dropped}
    assert "near_full_frame" in reasons["almost_full"]
    assert "iou_duplicate" in reasons["obj_low"]


def test_apply_neutral_background_handles_rgba_and_opaque_rgb() -> None:
    # 1) RGBA transparency composite
    rgba = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    draw = ImageDraw.Draw(rgba)
    draw.rectangle((20, 20, 44, 44), fill=(10, 20, 30, 255))
    out_rgba = apply_neutral_background(rgba, "#F0E0D0")
    assert out_rgba.mode == "RGB"
    assert out_rgba.getpixel((2, 2)) == (0xF0, 0xE0, 0xD0)
    assert out_rgba.getpixel((32, 32)) == (10, 20, 30)

    # 2) Opaque RGB border-connected cutout preserves subject center
    rgb = Image.new("RGB", (128, 128), (20, 200, 20))
    draw_rgb = ImageDraw.Draw(rgb)
    draw_rgb.ellipse((36, 36, 92, 92), fill=(180, 30, 30))
    out_rgb = apply_neutral_background(rgb, "#FFFFFF")
    assert out_rgb.mode == "RGB"
    corner = out_rgb.getpixel((2, 2))
    center = out_rgb.getpixel((64, 64))
    assert corner == pytest.approx((255, 255, 255), abs=5)
    assert center == pytest.approx((180, 30, 30), abs=5)
