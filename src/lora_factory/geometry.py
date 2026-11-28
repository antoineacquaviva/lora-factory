"""Deterministic local Pillow geometry, bucketing, IoU dedup, and neutral cutout."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

from PIL import Image, ImageFilter

from lora_factory.schemas import BoundingBox2D


@dataclass(frozen=True)
class CandidateBox:
    """Normalized detection candidate before local geometric filtering."""

    box_2d: BoundingBox2D
    label: str = ""
    confidence: float = 1.0


def parse_ratio(ratio_str: str) -> float:
    """Parse a 'W:H' ratio string into width / height float."""
    w_str, h_str = ratio_str.split(":", 1)
    return int(w_str) / int(h_str)


def select_nearest_bucket_ratio(width: int, height: int, bucket_ratios: list[str]) -> str:
    """Pick the bucket ratio minimizing symmetric log-space aspect distortion."""
    aspect = width / max(1, height)
    return min(
        bucket_ratios,
        key=lambda r: abs(math.log(aspect / parse_ratio(r))),
    )


def pixels_to_box_2d(
    left: int,
    top: int,
    right: int,
    bottom: int,
    img_w: int,
    img_h: int,
) -> BoundingBox2D:
    """Convert pixel crop coordinates back to normalized [0..1000] BoundingBox2D."""
    ymin = max(0, min(999, round((top / img_h) * 1000)))
    xmin = max(0, min(999, round((left / img_w) * 1000)))
    ymax = max(ymin + 1, min(1000, round((bottom / img_h) * 1000)))
    xmax = max(xmin + 1, min(1000, round((right / img_w) * 1000)))
    return BoundingBox2D(ymin=ymin, xmin=xmin, ymax=ymax, xmax=xmax)


def fit_pixels_to_ratio(
    left: int,
    top: int,
    right: int,
    bottom: int,
    img_w: int,
    img_h: int,
    target_ratio_str: str,
) -> tuple[int, int, int, int]:
    """Adjust a pixel rectangle to match target_ratio without stretching.

    Prefers expanding around the box center inside image bounds so detected
    subject edges are preserved; contracts smoothly if image borders restrict
    expansion.
    """
    target_ratio = parse_ratio(target_ratio_str)
    box_w = max(1, right - left)
    box_h = max(1, bottom - top)
    cx = (left + right) / 2.0
    cy = (top + bottom) / 2.0

    current_ratio = box_w / box_h
    if current_ratio < target_ratio:
        # Box is narrower than target: try expanding width first.
        desired_w = min(float(img_w), box_h * target_ratio)
        desired_h = desired_w / target_ratio
        if desired_h > img_h:
            desired_h = float(img_h)
            desired_w = min(float(img_w), desired_h * target_ratio)
    else:
        # Box is wider than target: try expanding height first.
        desired_h = min(float(img_h), box_w / target_ratio)
        desired_w = desired_h * target_ratio
        if desired_w > img_w:
            desired_w = float(img_w)
            desired_h = min(float(img_h), desired_w / target_ratio)

    final_w = max(1, min(img_w, round(desired_w)))
    final_h = max(1, min(img_h, round(desired_h)))

    new_left = round(cx - final_w / 2.0)
    new_top = round(cy - final_h / 2.0)

    # Clamp inside image bounds while preserving exact dimensions.
    new_left = max(0, min(new_left, img_w - final_w))
    new_top = max(0, min(new_top, img_h - final_h))
    return (new_left, new_top, new_left + final_w, new_top + final_h)


def fit_box_to_nearest_bucket(
    box: BoundingBox2D,
    img_w: int,
    img_h: int,
    bucket_ratios: list[str],
) -> tuple[tuple[int, int, int, int], BoundingBox2D, str]:
    """Snap a normalized box to its nearest bucket ratio within pixel bounds."""
    left, top, right, bottom = box.to_pixels(img_w, img_h)
    ratio = select_nearest_bucket_ratio(right - left, bottom - top, bucket_ratios)
    px = fit_pixels_to_ratio(left, top, right, bottom, img_w, img_h, ratio)
    fitted_box = pixels_to_box_2d(*px, img_w=img_w, img_h=img_h)
    return px, fitted_box, ratio


def deduplicate_candidates_iou(
    candidates: list[CandidateBox],
    iou_threshold: float,
    *,
    drop_near_full_frame: bool = False,
) -> tuple[list[CandidateBox], list[tuple[CandidateBox, str]]]:
    """Greedy NMS-style IoU deduplication ordered by confidence then area."""
    ordered = sorted(
        candidates,
        key=lambda c: (c.confidence, c.box_2d.area()),
        reverse=True,
    )
    full_box = BoundingBox2D(ymin=0, xmin=0, ymax=1000, xmax=1000)
    kept: list[CandidateBox] = []
    dropped: list[tuple[CandidateBox, str]] = []

    for cand in ordered:
        if drop_near_full_frame and cand.box_2d.iou(full_box) >= iou_threshold:
            dropped.append((cand, f"near_full_frame_iou>={iou_threshold:.2f}"))
            continue
        if any(cand.box_2d.iou(existing.box_2d) >= iou_threshold for existing in kept):
            dropped.append((cand, f"iou_duplicate>={iou_threshold:.2f}"))
            continue
        kept.append(cand)
    return kept, dropped


def _parse_hex_rgb(hex_color: str) -> tuple[int, int, int]:
    clean = hex_color.lstrip("#")
    return (int(clean[0:2], 16), int(clean[2:4], 16), int(clean[4:6], 16))


def apply_neutral_background(
    image: Image.Image,
    hex_color: str = "#FFFFFF",
    color_tolerance: int = 34,
) -> Image.Image:
    """Composite onto a neutral solid background.

    - If the image carries transparency (RGBA/LA/PA/P with alpha), uses its alpha channel.
    - Otherwise performs a fast border-connected background flood matte on a work grid
      with soft feathering so interior pixels of the subject are preserved.
    """
    bg_rgb = _parse_hex_rgb(hex_color)
    has_alpha = image.mode in ("RGBA", "LA", "PA") or (
        image.mode == "P" and "transparency" in image.info
    )
    if has_alpha:
        rgba = image.convert("RGBA")
        canvas = Image.new("RGBA", rgba.size, (*bg_rgb, 255))
        return Image.alpha_composite(canvas, rgba).convert("RGB")

    rgb = image.convert("RGB")
    orig_w, orig_h = rgb.size
    # Compute border-connected background mask on a capped work resolution for speed.
    work_scale = min(1.0, 256.0 / max(orig_w, orig_h))
    work_w = max(8, round(orig_w * work_scale))
    work_h = max(8, round(orig_h * work_scale))
    small = rgb.resize((work_w, work_h), Image.Resampling.BILINEAR)
    px = small.load()
    assert px is not None

    # Sample border pixels to estimate the dominant backdrop color.
    border_samples: list[tuple[int, int, int]] = []
    for x in range(work_w):
        border_samples.append(px[x, 0])
        border_samples.append(px[x, work_h - 1])
    for y in range(work_h):
        border_samples.append(px[0, y])
        border_samples.append(px[work_w - 1, y])

    med_r = sorted(c[0] for c in border_samples)[len(border_samples) // 2]
    med_g = sorted(c[1] for c in border_samples)[len(border_samples) // 2]
    med_b = sorted(c[2] for c in border_samples)[len(border_samples) // 2]
    tol_sq = (color_tolerance * color_tolerance) * 3

    def _is_bg(x: int, y: int) -> bool:
        r, g, b = px[x, y]
        dr = r - med_r
        dg = g - med_g
        db = b - med_b
        return (dr * dr + dg * dg + db * db) <= tol_sq

    visited = bytearray(work_w * work_h)
    bg_mask = bytearray(work_w * work_h)
    queue: deque[tuple[int, int]] = deque()

    def _enqueue(x: int, y: int) -> None:
        idx = y * work_w + x
        if not visited[idx] and _is_bg(x, y):
            visited[idx] = 1
            bg_mask[idx] = 1
            queue.append((x, y))

    for x in range(work_w):
        _enqueue(x, 0)
        _enqueue(x, work_h - 1)
    for y in range(work_h):
        _enqueue(0, y)
        _enqueue(work_w - 1, y)

    while queue:
        cx, cy = queue.popleft()
        if cx > 0:
            _enqueue(cx - 1, cy)
        if cx + 1 < work_w:
            _enqueue(cx + 1, cy)
        if cy > 0:
            _enqueue(cx, cy - 1)
        if cy + 1 < work_h:
            _enqueue(cx, cy + 1)

    fg_bytes = bytes(0 if b else 255 for b in bg_mask)
    fg_mask_small = Image.frombytes("L", (work_w, work_h), fg_bytes)
    fg_mask = fg_mask_small.resize((orig_w, orig_h), Image.Resampling.BILINEAR).filter(
        ImageFilter.GaussianBlur(radius=1.2)
    )
    canvas = Image.new("RGB", (orig_w, orig_h), bg_rgb)
    return Image.composite(rgb, canvas, fg_mask)
