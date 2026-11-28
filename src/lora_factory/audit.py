"""Serverless static HTML audit board generator (zero Flask, <=1s re-generation)."""

from __future__ import annotations

import base64
import hashlib
import html
import io
from collections import Counter
from pathlib import Path

from PIL import Image, ImageOps

from lora_factory.schemas import CropRecord, CropScale, DatasetManifest, FilterSpec


def load_manifest(run_dir: Path) -> DatasetManifest:
    """Load persisted DatasetManifest from runs/<filter>/manifest.json."""
    manifest_path = run_dir / "manifest.json"
    if not manifest_path.is_file():
        msg = f"Manifest not found at {manifest_path}. Run `lora-factory extract` first."
        raise FileNotFoundError(msg)
    return DatasetManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))


def save_manifest(run_dir: Path, manifest: DatasetManifest) -> Path:
    """Persist DatasetManifest cleanly to runs/<filter>/manifest.json."""
    manifest_path = run_dir / "manifest.json"
    manifest_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    return manifest_path


def _cached_thumbnail_data_uri(image_path: Path, max_px: int, cache_dir: Path) -> str:
    """Return a base64 JPEG data URI using an on-disk mtime/size cache for <1s re-audits."""
    if not image_path.is_file():
        return ""

    stat = image_path.stat()
    key_raw = f"{image_path.resolve()}|{stat.st_mtime_ns}|{stat.st_size}|{max_px}"
    key = hashlib.sha1(key_raw.encode("utf-8")).hexdigest()[:20]
    cache_file = cache_dir / f"{key}.b64"
    if cache_file.is_file():
        return f"data:image/jpeg;base64,{cache_file.read_text(encoding='ascii')}"

    with Image.open(image_path) as opened:
        rgb = ImageOps.exif_transpose(opened).convert("RGB")
        rgb.thumbnail((max_px, max_px), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=82, optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    cache_file.write_text(b64, encoding="ascii")
    return f"data:image/jpeg;base64,{b64}"


def _box_status(crop: CropRecord) -> str:
    if not crop.kept:
        return "dropped"
    if crop.blacklisted:
        return "blacklisted"
    return "active"


def _render_source_svg_boxes(crops: list[CropRecord]) -> str:
    rects: list[str] = []
    for crop in crops:
        status = _box_status(crop)
        b = crop.box_2d
        w = b.xmax - b.xmin
        h = b.ymax - b.ymin
        if status == "active" and crop.scale is CropScale.FULL_SHOT:
            stroke = "#38bdf8"
            dash = "16 10"
            opacity = "0.75"
        elif status == "active":
            stroke = "#22c55e"
            dash = ""
            opacity = "0.95"
        elif status == "blacklisted":
            stroke = "#f59e0b"
            dash = "10 8"
            opacity = "0.9"
        else:
            stroke = "#ef4444"
            dash = "8 8"
            opacity = "0.6"

        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        label_text = html.escape(f"{crop.crop_id} ({crop.bucket_ratio})")
        title_detail = html.escape(
            f"{crop.crop_id} | {status} | {crop.label} | {crop.drop_reason or 'ok'}"
        )
        rects.append(
            f'<g opacity="{opacity}">'
            f"<title>{title_detail}</title>"
            f'<rect x="{b.xmin}" y="{b.ymin}" width="{w}" height="{h}" '
            f'fill="none" stroke="{stroke}" stroke-width="6"{dash_attr} />'
            f'<rect x="{b.xmin}" y="{max(0, b.ymin - 28)}" '
            f'width="{min(1000 - b.xmin, max(180, len(label_text) * 14))}" height="28" '
            f'fill="{stroke}" rx="4" />'
            f'<text x="{b.xmin + 8}" y="{max(20, b.ymin - 7)}" '
            f'fill="#0f172a" font-size="20" font-family="monospace" font-weight="700">'
            f"{label_text}</text>"
            "</g>"
        )
    return "\n".join(rects)


def _render_token_stats_section(manifest: DatasetManifest, threshold: float) -> str:
    if not manifest.token_stats:
        return (
            '<div class="empty-note">'
            "Aucune statistique frequentielle encore calculee. "
            "Lancez <code>uv run lora-factory caption specs/&lt;filtre&gt;.yaml</code> "
            "(Jalon 2) puis relancez <code>audit</code>."
            "</div>"
        )

    rows: list[str] = []
    for stat in sorted(manifest.token_stats, key=lambda s: (-s.document_frequency, s.token)):
        pct = stat.document_frequency * 100.0
        row_cls = "leak-row" if stat.flagged_leak else ""
        badge = (
            '<span class="badge badge-danger">PURGE</span>'
            if stat.purged
            else (
                '<span class="badge badge-warn">ALERTE FUITE</span>'
                if stat.flagged_leak
                else '<span class="badge badge-ok">OK</span>'
            )
        )
        rows.append(
            f'<tr class="{row_cls}">'
            f"<td><code>{html.escape(stat.token)}</code></td>"
            f"<td>{stat.document_count}</td>"
            f'<td><div class="bar-wrap"><div class="bar-fill" style="width:{min(100.0, pct):.1f}%">'
            f"</div><span>{pct:.1f}%</span></div></td>"
            f"<td>{badge}</td>"
            "</tr>"
        )
    return (
        f'<p class="muted">Seuil anti-fuite configure : <strong>{threshold * 100:.0f}%</strong></p>'
        '<table class="stats-table">'
        "<thead><tr><th>Token</th><th>Docs</th><th>Frequence</th><th>Statut</th></tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table>"
    )


def generate_audit_report(
    spec: FilterSpec,
    *,
    base_dir: Path | None = None,
) -> tuple[Path, DatasetManifest]:
    """Apply spec.audit.blacklist to manifest.json and render standalone audit_report.html."""
    root = base_dir if base_dir is not None else Path.cwd()
    run_dir = spec.run_dir(root)
    manifest = load_manifest(run_dir)

    blacklist_set = set(spec.audit.blacklist)
    for crop in manifest.crops:
        crop.blacklisted = crop.crop_id in blacklist_set
    save_manifest(run_dir, manifest)

    cache_dir = run_dir / ".audit_thumbs"
    cache_dir.mkdir(parents=True, exist_ok=True)
    max_px = spec.audit.thumbnail_max_px

    active_crops = [c for c in manifest.crops if c.kept and not c.blacklisted]
    active_full = [c for c in active_crops if c.scale is CropScale.FULL_SHOT]
    active_detail = [c for c in active_crops if c.scale is CropScale.DETAIL_CROP]
    blacklisted_crops = [c for c in manifest.crops if c.kept and c.blacklisted]
    dropped_crops = [c for c in manifest.crops if not c.kept]

    full_share = (len(active_full) / len(active_crops) * 100.0) if active_crops else 0.0
    bucket_counts = Counter(c.bucket_ratio for c in active_crops)

    crops_by_source: dict[str, list[CropRecord]] = {}
    for crop in manifest.crops:
        crops_by_source.setdefault(crop.source_image, []).append(crop)

    # Render source originals with SVG box_2d overlays
    source_cards: list[str] = []
    for src in manifest.source_images:
        uri = _cached_thumbnail_data_uri(Path(src.path), max_px=max_px, cache_dir=cache_dir)
        src_crops = crops_by_source.get(src.filename, [])
        svg_boxes = _render_source_svg_boxes(src_crops)
        active_n = sum(1 for c in src_crops if _box_status(c) == "active")
        source_cards.append(
            '<article class="source-card">'
            f'<div class="card-head"><strong>{html.escape(src.filename)}</strong>'
            f'<span class="muted">{src.width}x{src.height} | {active_n} actif(s) / '
            f"{len(src_crops)} boite(s)</span></div>"
            '<div class="overlay-box">'
            f'<img src="{uri}" alt="{html.escape(src.filename)}" loading="lazy" />'
            f'<svg viewBox="0 0 1000 1000" preserveAspectRatio="none">{svg_boxes}</svg>'
            "</div>"
            "</article>"
        )

    # Render crop gallery cards
    crop_cards: list[str] = []
    for crop in manifest.crops:
        status = _box_status(crop)
        cap = manifest.captions.get(crop.crop_id)
        caption_html = (
            f'<p class="caption-text">{html.escape(cap.final_caption)}</p>'
            if cap and cap.final_caption
            else '<p class="caption-pending">Caption en attente (Jalon 2)</p>'
        )
        purged_html = ""
        if cap and cap.purged_tags:
            tags_str = html.escape(", ".join(cap.purged_tags))
            purged_html = f'<div class="purged-line">Purges anti-fuite : {tags_str}</div>'

        img_html = '<div class="no-thumb">Crop non conserve</div>'
        if crop.crop_path:
            thumb_uri = _cached_thumbnail_data_uri(
                Path(crop.crop_path), max_px=max_px, cache_dir=cache_dir
            )
            if thumb_uri:
                img_html = (
                    f'<img class="crop-img" src="{thumb_uri}" '
                    f'alt="{html.escape(crop.crop_id)}" loading="lazy" />'
                )

        badge_cls = {
            "active": "badge-ok",
            "blacklisted": "badge-warn",
            "dropped": "badge-danger",
        }[status]
        checked_attr = "checked" if crop.blacklisted else ""
        reason_line = (
            f'<div class="drop-reason">{html.escape(crop.drop_reason)}</div>'
            if crop.drop_reason
            else ""
        )
        scale_label = "FULL SHOT" if crop.scale is CropScale.FULL_SHOT else "DETAIL CROP"
        crop_cards.append(
            f'<article class="crop-card status-{status}" data-status="{status}" '
            f'data-scale="{crop.scale.value}">'
            f'<div class="crop-thumb-wrap">{img_html}</div>'
            '<div class="crop-meta">'
            f'<div class="crop-id-row"><code>{html.escape(crop.crop_id)}</code>'
            f'<span class="badge {badge_cls}">{status.upper()}</span></div>'
            f'<div class="meta-tags"><span>{scale_label}</span>'
            f"<span>{crop.width}x{crop.height}</span>"
            f"<span>ratio {html.escape(crop.bucket_ratio)}</span></div>"
            f'<div class="muted">Source: {html.escape(crop.source_image)}'
            f"{' | ' + html.escape(crop.label) if crop.label else ''}</div>"
            f"{reason_line}{caption_html}{purged_html}"
            '<label class="bl-toggle">'
            f'<input type="checkbox" class="bl-check" value="{html.escape(crop.crop_id)}" '
            f"{checked_attr} /> Blacklister dans YAML"
            "</label>"
            "</div></article>"
        )

    bucket_pills = (
        "".join(
            f'<span class="bucket-pill"><strong>{html.escape(ratio)}</strong>: {count}</span>'
            for ratio, count in sorted(bucket_counts.items())
        )
        or '<span class="muted">Aucun crop actif</span>'
    )

    initial_blacklist_yaml = (
        "audit:\n  blacklist:\n"
        + "".join(f'    - "{html.escape(cid)}"\n' for cid in spec.audit.blacklist)
        if spec.audit.blacklist
        else "audit:\n  blacklist: []\n"
    )

    token_section_html = _render_token_stats_section(
        manifest, spec.captioning.leak_frequency_threshold
    )
    flagged_leaks_n = sum(1 for s in manifest.token_stats if s.flagged_leak)
    purged_leaks_n = sum(1 for s in manifest.token_stats if s.purged)
    target_full_pct = spec.extraction.full_image_ratio * 100.0
    esc_name = html.escape(spec.name)

    page_html = f"""<!doctype html>
<html lang="fr">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Audit LoRA — {esc_name}</title>
<style>
  :root {{
    --bg: #0b1120; --panel: #111827; --card: #1e293b; --border: #334155;
    --text: #f1f5f9; --muted: #94a3b8; --ok: #22c55e; --warn: #f59e0b;
    --danger: #ef4444; --accent: #38bdf8;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 24px; background: var(--bg); color: var(--text);
    font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; line-height: 1.45;
  }}
  h1, h2 {{ margin: 0 0 12px; }}
  h2 {{ margin-top: 32px; border-bottom: 1px solid var(--border); padding-bottom: 6px; }}
  code {{ background: #0f172a; padding: 2px 6px; border-radius: 4px; font-size: 0.88em; }}
  .muted {{ color: var(--muted); font-size: 0.86em; }}
  .kpi-grid {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
    gap: 12px; margin: 16px 0;
  }}
  .kpi {{
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 14px;
  }}
  .kpi .val {{ font-size: 1.65rem; font-weight: 700; color: var(--accent); }}
  .bucket-row {{ display: flex; flex-wrap: wrap; gap: 8px; margin: 10px 0 20px; }}
  .bucket-pill {{
    background: var(--card); border: 1px solid var(--border);
    padding: 4px 10px; border-radius: 999px; font-size: 0.85rem;
  }}
  .source-grid {{
    display: grid; grid-template-columns: repeat(auto-fill, minmax(360px, 1fr)); gap: 16px;
  }}
  .source-card {{
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 12px;
  }}
  .card-head {{ display: flex; justify-content: space-between; margin-bottom: 8px; gap: 8px; }}
  .overlay-box {{
    position: relative; width: 100%; background: #020617; border-radius: 6px; overflow: hidden;
  }}
  .overlay-box img {{ display: block; width: 100%; height: auto; }}
  .overlay-box svg {{
    position: absolute; inset: 0; width: 100%; height: 100%; pointer-events: auto;
  }}
  .filter-bar {{ display: flex; flex-wrap: wrap; gap: 8px; margin: 12px 0 16px; }}
  .filter-btn {{
    background: var(--card); color: var(--text); border: 1px solid var(--border);
    padding: 6px 12px; border-radius: 6px; cursor: pointer; font-weight: 600;
  }}
  .filter-btn.active {{ background: var(--accent); color: #0f172a; border-color: var(--accent); }}
  .crop-grid {{
    display: grid; grid-template-columns: repeat(auto-fill, minmax(260px, 1fr)); gap: 14px;
  }}
  .crop-card {{
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px;
    overflow: hidden; display: flex; flex-direction: column;
  }}
  .crop-card.status-blacklisted {{ border-color: var(--warn); opacity: 0.8; }}
  .crop-card.status-dropped {{ border-color: var(--danger); opacity: 0.65; }}
  .crop-thumb-wrap {{
    background: #020617; height: 220px; display: flex; align-items: center; justify-content: center;
  }}
  .crop-img {{ max-width: 100%; max-height: 100%; object-fit: contain; }}
  .no-thumb {{ color: var(--muted); font-size: 0.85rem; }}
  .crop-meta {{ padding: 12px; display: flex; flex-direction: column; gap: 6px; flex: 1; }}
  .crop-id-row {{ display: flex; justify-content: space-between; align-items: center; gap: 6px; }}
  .meta-tags {{
    display: flex; flex-wrap: wrap; gap: 6px; font-size: 0.78rem; color: var(--muted);
  }}
  .meta-tags span {{ background: var(--card); padding: 2px 6px; border-radius: 4px; }}
  .badge {{ font-size: 0.72rem; font-weight: 700; padding: 2px 7px; border-radius: 999px; }}
  .badge-ok {{ background: rgba(34,197,94,0.2); color: #4ade80; }}
  .badge-warn {{ background: rgba(245,158,11,0.2); color: #fbbf24; }}
  .badge-danger {{ background: rgba(239,68,68,0.2); color: #f87171; }}
  .drop-reason {{ color: #fca5a5; font-size: 0.8rem; }}
  .caption-text {{ font-size: 0.84rem; margin: 4px 0; color: #e2e8f0; }}
  .caption-pending {{ font-size: 0.8rem; margin: 4px 0; color: var(--muted); font-style: italic; }}
  .purged-line {{ font-size: 0.78rem; color: #fbbf24; }}
  .bl-toggle {{ margin-top: auto; padding-top: 6px; font-size: 0.82rem; cursor: pointer; }}
  .yaml-panel {{
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px;
    padding: 14px; margin-top: 14px;
  }}
  pre {{ background: #020617; padding: 12px; border-radius: 6px; overflow-x: auto; margin: 8px 0; }}
  .stats-table {{
    width: 100%; border-collapse: collapse; background: var(--panel); border-radius: 8px;
  }}
  .stats-table th, .stats-table td {{
    padding: 8px 10px; border-bottom: 1px solid var(--border); text-align: left;
  }}
  .leak-row {{ background: rgba(239,68,68,0.08); }}
  .bar-wrap {{ display: flex; align-items: center; gap: 8px; }}
  .bar-fill {{ height: 8px; background: var(--accent); border-radius: 4px; min-width: 2px; }}
  .empty-note {{
    background: var(--panel); padding: 14px; border-radius: 8px; color: var(--muted);
  }}
  .hidden {{ display: none !important; }}
</style>
</head>
<body>
<header>
  <h1>lora-factory v2 — Planche d'audit : <code>{esc_name}</code></h1>
  <p class="muted">
    Mode : <strong>{html.escape(spec.mode.value)}</strong> |
    Trigger : <code>{html.escape(spec.trigger_word)}</code> |
    Spec 100% statique autonome (zero serveur web)
  </p>
</header>

<section class="kpi-grid">
  <div class="kpi">
    <div class="muted">Originaux</div>
    <div class="val">{len(manifest.source_images)}</div>
  </div>
  <div class="kpi">
    <div class="muted">Crops actifs</div>
    <div class="val">{len(active_crops)}</div>
  </div>
  <div class="kpi">
    <div class="muted">Full / Detail</div>
    <div class="val">{len(active_full)} / {len(active_detail)}</div>
    <div class="muted">Full share: {full_share:.1f}% (cible &ge; {target_full_pct:.0f}%)</div>
  </div>
  <div class="kpi">
    <div class="muted">Blacklistes</div>
    <div class="val">{len(blacklisted_crops)}</div>
  </div>
  <div class="kpi">
    <div class="muted">Ecartes (IoU/Res)</div>
    <div class="val">{len(dropped_crops)}</div>
  </div>
  <div class="kpi">
    <div class="muted">Fuites (purge / alerte)</div>
    <div class="val">{purged_leaks_n} / {flagged_leaks_n}</div>
    <div class="muted">Captiones : {len(manifest.captions)}</div>
  </div>
</section>

<div class="bucket-row">
  <span class="muted" style="align-self:center;">Buckets actifs :</span>
  {bucket_pills}
</div>

<h2>1. Originaux &amp; Boites <code>box_2d</code></h2>
<p class="muted">
  Vert = detail actif | Bleu pointille = full shot | Orange = blackliste | Rouge = ecarte
</p>
<section class="source-grid">
  {"".join(source_cards)}
</section>

<h2>2. Galerie des Crops &amp; Selection Blacklist</h2>
<div class="filter-bar">
  <button class="filter-btn active" data-filter="all">Tous ({len(manifest.crops)})</button>
  <button class="filter-btn" data-filter="active">Actifs ({len(active_crops)})</button>
  <button class="filter-btn" data-filter="full_shot">Full Shot ({len(active_full)})</button>
  <button class="filter-btn" data-filter="detail_crop">Detail Crop ({len(active_detail)})</button>
  <button class="filter-btn" data-filter="blacklisted">
    Blacklistes ({len(blacklisted_crops)})
  </button>
  <button class="filter-btn" data-filter="dropped">Ecartes ({len(dropped_crops)})</button>
</div>
<section class="crop-grid">
  {"".join(crop_cards)}
</section>

<section class="yaml-panel">
  <strong>
    Extrait YAML <code>audit.blacklist</code> (copier dans
    <code>specs/{esc_name}.yaml</code> puis relancer
    <code>uv run lora-factory audit</code>) :
  </strong>
  <pre id="blacklist-yaml">{initial_blacklist_yaml}</pre>
  <button class="filter-btn" id="copy-yaml-btn" type="button">Copier YAML</button>
</section>

<h2>3. Audit Frequentiel &amp; Anti-Fuite</h2>
<section>
  {token_section_html}
</section>

<script>
(() => {{
  const cards = Array.from(document.querySelectorAll('.crop-card'));
  const buttons = Array.from(document.querySelectorAll('.filter-btn[data-filter]'));
  buttons.forEach((btn) => {{
    btn.addEventListener('click', () => {{
      buttons.forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      const mode = btn.dataset.filter;
      cards.forEach((card) => {{
        const st = card.dataset.status;
        const sc = card.dataset.scale;
        const show =
          mode === 'all' ||
          mode === st ||
          (mode === sc && st === 'active');
        card.classList.toggle('hidden', !show);
      }});
    }});
  }});

  const checks = Array.from(document.querySelectorAll('.bl-check'));
  const pre = document.getElementById('blacklist-yaml');
  const updateYaml = () => {{
    const selected = checks.filter((c) => c.checked).map((c) => c.value);
    if (!selected.length) {{
      pre.textContent = 'audit:\\n  blacklist: []\\n';
    }} else {{
      const lines = selected.map((id) => `    - "${{id}}"`).join('\\n');
      pre.textContent = 'audit:\\n  blacklist:\\n' + lines + '\\n';
    }}
  }};
  checks.forEach((chk) => chk.addEventListener('change', updateYaml));

  const copyBtn = document.getElementById('copy-yaml-btn');
  copyBtn.addEventListener('click', async () => {{
    try {{
      await navigator.clipboard.writeText(pre.textContent);
      copyBtn.textContent = 'Copie !';
      setTimeout(() => (copyBtn.textContent = 'Copier YAML'), 1200);
    }} catch {{
      copyBtn.textContent = 'Selectionnez manuellement';
    }}
  }});
}})();
</script>
</body>
</html>
"""

    output_path = run_dir / spec.audit.output_filename
    output_path.write_text(page_html, encoding="utf-8")
    return output_path, manifest
