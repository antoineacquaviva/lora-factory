"""Offline unit tests for Cloud Batch L4 Spot img2img stylization (`lora-factory apply`)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from PIL import Image, ImageDraw
from typer.testing import CliRunner

from lora_factory.apply import (
    build_apply_batch_job_spec,
    gcs_uri_to_mount_path,
    parse_strengths,
    run_apply,
)
from lora_factory.cli import app
from lora_factory.schemas import CropRecord, FilterSpec
from lora_factory.train import GCS_MOUNT_ROOT, find_latest_gcs_job_id, worker_image_uri
from lora_factory.worker_apply import (
    compute_sdxl_dimensions,
    extract_canny_image,
    render_comparison_gallery,
)


def _spec(tmp_path: Path) -> FilterSpec:
    return FilterSpec.model_validate(
        {
            "name": "amazonia_test",
            "mode": "style_filter",
            "trigger_word": "amz_v2",
            "raw_images_dir": str(tmp_path / "raw"),
            "work_dir": str(tmp_path / "runs"),
            "captioning": {"forbidden_terms": ["tribal", "painting"]},
            "training": {
                "targets": ["sdxl"],
                "gcp_region": "europe-west4",
                "gcs_bucket": "amazonia-sim-runs",
                "gcs_prefix": "lora-factory",
            },
        }
    )


def test_compute_sdxl_dimensions_preserves_aspect_and_snaps_to_64() -> None:
    assert compute_sdxl_dimensions(1000, 1000) == (1024, 1024)
    w_land, h_land = compute_sdxl_dimensions(1600, 900)
    assert w_land % 64 == 0 and h_land % 64 == 0
    assert w_land > h_land
    w_port, h_port = compute_sdxl_dimensions(900, 1600)
    assert w_port % 64 == 0 and h_port % 64 == 0
    assert h_port > w_port


def test_parse_strengths_and_gcs_mount_translation() -> None:
    assert parse_strengths("0.45, 0.6, 0.75") == [0.45, 0.6, 0.75]
    with pytest.raises(ValueError, match="Invalid img2img strength"):
        parse_strengths("0.45,1.5")

    mounted = gcs_uri_to_mount_path(
        "gs://amazonia-sim-runs/lora-factory/x/y.safetensors",
        expected_bucket="amazonia-sim-runs",
    )
    assert mounted == f"{GCS_MOUNT_ROOT}/lora-factory/x/y.safetensors"


def test_apply_batch_spec_enforces_spot_l4_and_cos_gcs_fuse(tmp_path: Path) -> None:
    spec = _spec(tmp_path)
    img_uri = worker_image_uri("amazonia-sim", "europe-west4", "lora-factory")
    batch = build_apply_batch_job_spec(
        spec,
        image_uri=img_uri,
        worker_script_mount_path=f"{GCS_MOUNT_ROOT}/lora-factory/apply/worker_apply.py",
        config_mount_path=f"{GCS_MOUNT_ROOT}/lora-factory/apply/apply_config.json",
    )
    inst = batch["allocationPolicy"]["instances"][0]
    assert inst["installGpuDrivers"] is True
    assert inst["policy"]["machineType"] == "g2-standard-8"
    assert inst["policy"]["provisioningModel"] == "SPOT"
    assert inst["policy"]["accelerators"] == [{"type": "nvidia-l4", "count": 1}]

    task = batch["taskGroups"][0]["taskSpec"]
    assert task["volumes"] == [
        {"gcs": {"remotePath": "amazonia-sim-runs"}, "mountPath": GCS_MOUNT_ROOT}
    ]
    container = task["runnables"][0]["container"]
    assert container["entrypoint"] == "python"
    assert container["commands"][0].endswith("worker_apply.py")


def test_find_latest_gcs_job_id_ignores_apply_and_inbox_dirs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import lora_factory.train as train_mod

    spec = _spec(tmp_path)
    listing = "\n".join(
        [
            "gs://amazonia-sim-runs/lora-factory/amazonia_test/apply/",
            "gs://amazonia-sim-runs/lora-factory/amazonia_test/audit_report.html",
            "gs://amazonia-sim-runs/lora-factory/amazonia_test/lf-train-amazonia-20261128-100000/",
            "gs://amazonia-sim-runs/lora-factory/amazonia_test/lf-train-amazonia-20261128-130000/",
            "gs://amazonia-sim-runs/lora-factory/amazonia_test/to_stylize/",
        ]
    )
    monkeypatch.setattr(train_mod, "_run_gcloud", lambda *_a, **_kw: (0, listing, ""))
    assert find_latest_gcs_job_id(spec) == "lf-train-amazonia-20261128-130000"


def test_render_comparison_gallery_and_dry_run_apply_cli(tmp_path: Path) -> None:
    in_dir = tmp_path / "photos"
    in_dir.mkdir()
    img = Image.new("RGB", (800, 600), (200, 210, 220))
    ImageDraw.Draw(img).ellipse((200, 120, 600, 480), fill=(60, 120, 90))
    img_file = in_dir / "my_photo.jpg"
    img.save(img_file, format="JPEG")

    spec = _spec(tmp_path)

    def _fake_describer(_im: Image.Image, _crop: CropRecord, _sp: FilterSpec) -> list[str]:
        return ["tribal painting", "green circle", "blue sky"]

    plan = run_apply(
        spec,
        input_source=str(in_dir),
        mode="controlnet_canny",
        base_dir=tmp_path,
        strengths=[0.45, 0.70],
        lora_scale=1.1,
        dry_run=True,
        sync_gcs=False,
        describer=_fake_describer,
    )
    assert plan.mode == "controlnet_canny"
    assert plan.input_count == 1
    assert plan.strengths == [0.45, 0.7]
    assert plan.lora_scale == 1.1
    assert plan.batch_job_path.is_file()

    cfg = json.loads((plan.batch_job_path.parent / "apply_config.json").read_text("utf-8"))
    # Forbidden term "tribal painting" must be stripped while subject tags remain
    assert cfg["mode"] == "controlnet_canny"
    assert "photograph" in cfg["negative_prompt"]
    assert cfg["items"][0]["prompt"].startswith("amz_v2, green circle, blue sky, full shot")
    assert (plan.batch_job_path.parent / "worker_apply.py").is_file()

    canny_img = extract_canny_image(img)
    assert canny_img.size == img.size
    canny_file = tmp_path / "my_photo__canny.png"
    canny_img.save(canny_file)

    # Render standalone HTML gallery offline
    gallery = render_comparison_gallery(
        [
            {
                "source_filename": "my_photo.jpg",
                "original_copy_path": str(img_file),
                "canny_path": str(canny_file),
                "width": 1152,
                "height": 896,
                "prompt": cfg["items"][0]["prompt"],
                "variants": [
                    {
                        "strength": 0.45,
                        "label": "Style libre (CN 0.45)",
                        "output_path": str(img_file),
                    }
                ],
            }
        ],
        tmp_path / "gallery.html",
        {
            "spec_name": "amazonia_test",
            "mode": "controlnet_canny",
            "trigger_word": "amz_v2",
            "lora_filename": "amazonia_test_sdxl.safetensors",
            "lora_scale": 1.1,
            "strengths": [0.45],
        },
    )
    html_text = gallery.read_text(encoding="utf-8")
    assert "my_photo.jpg" in html_text
    assert "Contours Canny" in html_text
    assert "Style libre (CN 0.45)" in html_text
    assert "data:image/jpeg;base64," in html_text

    # CLI smoke test
    spec_yaml = tmp_path / "amazonia_test.yaml"
    spec_yaml.write_text(yaml.safe_dump(spec.model_dump(mode="json"), sort_keys=False))
    runner = CliRunner()
    res = runner.invoke(
        app,
        [
            "apply",
            str(spec_yaml),
            "--input",
            str(in_dir),
            "--prompt",
            "a sunlit village",
            "--dry-run",
            "--no-sync",
        ],
    )
    assert res.exit_code == 0, res.output
    assert "APPLY DRY-RUN READY" in res.stdout
