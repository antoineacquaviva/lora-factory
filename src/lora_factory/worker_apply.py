"""Self-contained Cloud Batch GPU worker script for SDXL img2img LoRA stylization.

Executed inside the existing `ai-toolkit-worker:latest` container via GCS Fuse:
    python /mnt/disks/gcs/.../worker_apply.py /mnt/disks/gcs/.../apply_config.json

Pure helpers (`compute_sdxl_dimensions`, `render_comparison_gallery`) avoid top-level
torch/diffusers imports so CPU unit tests and verify_gate.py stay fast and offline.
"""

from __future__ import annotations

import base64
import html
import io
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps


def compute_sdxl_dimensions(
    width: int,
    height: int,
    target_area: int = 1024 * 1024,
    multiple: int = 64,
    min_side: int = 512,
    max_side: int = 1536,
) -> tuple[int, int]:
    """Compute aspect-preserving SDXL dimensions snapped to multiples of 64."""
    aspect = max(0.25, min(4.0, width / max(1, height)))
    raw_h = math.sqrt(target_area / aspect)
    raw_w = raw_h * aspect

    def _snap(val: float) -> int:
        clamped = max(float(min_side), min(float(max_side), val))
        return max(min_side, min(max_side, round(clamped / multiple) * multiple))

    return _snap(raw_w), _snap(raw_h)


def _thumb_data_uri(img_path: Path, max_px: int = 440) -> str:
    if not img_path.is_file():
        return ""
    with Image.open(img_path) as opened:
        rgb = ImageOps.exif_transpose(opened).convert("RGB")
        rgb.thumbnail((max_px, max_px), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=84, optimize=True)
    return f"data:image/jpeg;base64,{base64.b64encode(buf.getvalue()).decode('ascii')}"


def render_comparison_gallery(
    records: list[dict[str, Any]],
    output_html: Path,
    meta: dict[str, Any],
) -> Path:
    """Render a standalone serverless HTML before/after stylization gallery."""
    strengths: list[float] = list(meta.get("strengths", []))
    spec_name = html.escape(str(meta.get("spec_name", "lora")))
    trigger_word = html.escape(str(meta.get("trigger_word", "")))
    lora_name = html.escape(str(meta.get("lora_filename", "")))
    lora_scale = meta.get("lora_scale", 0.85)

    rows_html: list[str] = []
    for rec in records:
        orig_name = html.escape(str(rec["source_filename"]))
        prompt_text = html.escape(str(rec["prompt"]))
        orig_uri = _thumb_data_uri(Path(rec["original_copy_path"]))

        cells = [
            '<div class="cell">'
            '<div class="cell-label">Original</div>'
            f'<img src="{orig_uri}" alt="Original {orig_name}" loading="lazy" />'
            f'<div class="cell-sub">{rec["width"]}x{rec["height"]}</div>'
            "</div>"
        ]
        for variant in rec["variants"]:
            st = float(variant["strength"])
            out_path = Path(variant["output_path"])
            out_uri = _thumb_data_uri(out_path)
            rel_name = html.escape(out_path.name)
            cells.append(
                '<div class="cell">'
                f'<div class="cell-label">Intensite {st:.2f}</div>'
                f'<img src="{out_uri}" alt="{rel_name}" loading="lazy" />'
                f'<div class="cell-sub"><code>{rel_name}</code></div>'
                "</div>"
            )

        rows_html.append(
            '<section class="item-block">'
            f'<div class="item-head"><strong>{orig_name}</strong>'
            f'<span class="prompt-pill">{prompt_text}</span></div>'
            f'<div class="grid">{"".join(cells)}</div>'
            "</section>"
        )

    strength_str = ", ".join(f"{s:.2f}" for s in strengths)
    page = f"""<!doctype html>
<html lang="fr">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Resultats Filtre LoRA — {spec_name}</title>
<style>
  :root {{
    --bg: #0b1120; --panel: #111827; --card: #1e293b; --border: #334155;
    --text: #f1f5f9; --muted: #94a3b8; --accent: #38bdf8;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 24px; background: var(--bg); color: var(--text);
    font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
  }}
  h1 {{ margin: 0 0 8px; }}
  .muted {{ color: var(--muted); font-size: 0.9rem; margin-bottom: 24px; }}
  code {{ background: #0f172a; padding: 2px 6px; border-radius: 4px; font-size: 0.85em; }}
  .item-block {{
    background: var(--panel); border: 1px solid var(--border);
    border-radius: 12px; padding: 16px; margin-bottom: 22px;
  }}
  .item-head {{
    display: flex; flex-wrap: wrap; gap: 10px; align-items: baseline; margin-bottom: 12px;
  }}
  .prompt-pill {{ color: var(--muted); font-size: 0.85rem; }}
  .grid {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr)); gap: 12px;
  }}
  .cell {{
    background: var(--card); border: 1px solid var(--border); border-radius: 8px;
    padding: 8px; display: flex; flex-direction: column; gap: 6px;
  }}
  .cell-label {{ font-weight: 700; color: var(--accent); font-size: 0.88rem; }}
  .cell img {{ width: 100%; height: auto; border-radius: 6px; display: block; }}
  .cell-sub {{ color: var(--muted); font-size: 0.78rem; word-break: break-all; }}
</style>
</head>
<body>
  <h1>Filtre LoRA — <code>{spec_name}</code> (Avant / Apres)</h1>
  <div class="muted">
    LoRA : <code>{lora_name}</code> (poids {lora_scale}) |
    Trigger : <code>{trigger_word}</code> |
    Intensites : {strength_str} |
    Images traitees : {len(records)}
  </div>
  {"".join(rows_html)}
</body>
</html>
"""
    output_html.write_text(page, encoding="utf-8")
    return output_html


def run_gpu_apply(config_path: Path) -> int:
    """Execute SDXL img2img LoRA stylization inside the Cloud Batch GPU container."""
    import torch
    from diffusers import EulerDiscreteScheduler, StableDiffusionXLImg2ImgPipeline

    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    print("=== lora-factory v2 Cloud Batch img2img Stylizer ===")
    print(f"PyTorch:        {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if not torch.cuda.is_available():
        print("ERROR: CUDA GPU not available.", file=sys.stderr)
        return 1

    props = torch.cuda.get_device_properties(0)
    print(f"GPU[0]:         {props.name} ({props.total_memory / (1024**3):.1f} GiB VRAM)")

    hf_cache = Path(os.environ.get("HF_HOME", "/tmp/hf_cache"))
    hf_cache.mkdir(parents=True, exist_ok=True)

    lora_path = Path(cfg["lora_mount_path"])
    if not lora_path.is_file():
        print(f"ERROR: LoRA file not found on GCS Fuse mount: {lora_path}", file=sys.stderr)
        return 1

    output_dir = Path(cfg["output_mount_dir"])
    originals_dir = output_dir / "originals"
    output_dir.mkdir(parents=True, exist_ok=True)
    originals_dir.mkdir(parents=True, exist_ok=True)

    base_model = cfg.get("base_model", "stabilityai/stable-diffusion-xl-base-1.0")
    lora_scale = float(cfg.get("lora_scale", 0.85))
    num_steps = int(cfg.get("num_inference_steps", 30))
    guidance = float(cfg.get("guidance_scale", 6.5))
    neg_prompt = str(
        cfg.get(
            "negative_prompt",
            "blurry, low quality, watermark, signature, jpeg artifacts, deformed",
        )
    )
    seed = int(cfg.get("seed", 42))
    strengths = [float(s) for s in cfg.get("strengths", [0.45, 0.60, 0.75])]

    t0 = time.perf_counter()
    print(f"Loading SDXL base model: {base_model} (bf16)...")
    pipe = StableDiffusionXLImg2ImgPipeline.from_pretrained(
        base_model,
        torch_dtype=torch.bfloat16,
        use_safetensors=True,
    )
    pipe.scheduler = EulerDiscreteScheduler.from_config(pipe.scheduler.config)
    pipe.to("cuda")

    print(f"Loading & fusing LoRA: {lora_path.name} (scale={lora_scale})...")
    pipe.load_lora_weights(str(lora_path.parent), weight_name=lora_path.name)
    pipe.fuse_lora(lora_scale=lora_scale)
    pipe.unload_lora_weights()
    print(f"Pipeline ready in {time.perf_counter() - t0:.1f}s")

    items: list[dict[str, Any]] = cfg["items"]
    records: list[dict[str, Any]] = []

    for idx, item in enumerate(items, start=1):
        src_path = Path(item["input_mount_path"])
        prompt = str(item["prompt"])
        if not src_path.is_file():
            print(f"WARNING: skipping missing input {src_path}", file=sys.stderr)
            continue

        with Image.open(src_path) as opened:
            orig_rgb = ImageOps.exif_transpose(opened).convert("RGB")
        target_w, target_h = compute_sdxl_dimensions(*orig_rgb.size)
        init_img = orig_rgb.resize((target_w, target_h), Image.Resampling.LANCZOS)

        orig_copy = originals_dir / src_path.name
        shutil.copy2(src_path, orig_copy)

        print(f"[{idx}/{len(items)}] {src_path.name} ({target_w}x{target_h}) | prompt={prompt!r}")
        variants: list[dict[str, Any]] = []
        for strength in strengths:
            gen = torch.Generator(device="cuda").manual_seed(seed)
            out_img = pipe(
                prompt=prompt,
                negative_prompt=neg_prompt,
                image=init_img,
                strength=strength,
                num_inference_steps=num_steps,
                guidance_scale=guidance,
                generator=gen,
            ).images[0]
            st_tag = f"s{int(round(strength * 100)):03d}"
            out_file = output_dir / f"{src_path.stem}__{st_tag}.png"
            out_img.save(out_file, format="PNG")
            print(f"    -> saved {out_file.name}")
            variants.append({"strength": strength, "output_path": str(out_file)})

        records.append(
            {
                "source_filename": src_path.name,
                "original_copy_path": str(orig_copy),
                "width": target_w,
                "height": target_h,
                "prompt": prompt,
                "variants": variants,
            }
        )

    meta = {
        "spec_name": cfg["spec_name"],
        "trigger_word": cfg["trigger_word"],
        "lora_filename": lora_path.name,
        "lora_scale": lora_scale,
        "strengths": strengths,
        "num_inference_steps": num_steps,
        "guidance_scale": guidance,
        "seed": seed,
    }
    gallery_path = render_comparison_gallery(records, output_dir / "gallery.html", meta)
    (output_dir / "apply_summary.json").write_text(
        json.dumps({"meta": meta, "records": records}, indent=2),
        encoding="utf-8",
    )
    print(f"DONE: {len(records)} image(s) stylized -> {gallery_path}")
    return 0


def main() -> int:
    if len(sys.argv) != 2:
        print("Usage: worker_apply.py <apply_config.json>", file=sys.stderr)
        return 2
    return run_gpu_apply(Path(sys.argv[1]))


if __name__ == "__main__":
    sys.exit(main())
