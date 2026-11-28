"""Offline unit tests for Stage 4 ai-toolkit configs, Cloud Batch L4 Spot spec, and FinOps."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from PIL import Image, ImageDraw
from typer.testing import CliRunner

from lora_factory.caption import run_captioning
from lora_factory.cli import app
from lora_factory.extract import run_extraction
from lora_factory.geometry import CandidateBox
from lora_factory.schemas import BaseModelTarget, BoundingBox2D, CropRecord, FilterSpec
from lora_factory.train import (
    DEFAULT_AI_TOOLKIT_COMMIT,
    GCS_MOUNT_ROOT,
    SMOKE_TEST_STEPS,
    build_ai_toolkit_config,
    build_batch_job_spec,
    run_training,
    worker_image_uri,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _sample_spec(tmp_path: Path) -> FilterSpec:
    return FilterSpec.model_validate(
        {
            "name": "linocut_gpu",
            "mode": "style_filter",
            "trigger_word": "lino_gpu_v2",
            "raw_images_dir": str(tmp_path / "raw"),
            "work_dir": str(tmp_path / "runs"),
            "extraction": {"min_resolution": 256, "max_crops_per_image": 1},
            "training": {
                "targets": ["sdxl", "flux"],
                "gcp_region": "europe-west4",
                "gcs_bucket": "amazonia-sim-runs",
                "gcs_prefix": "lora-factory",
                "artifact_registry_repo": "lora-factory",
                "steps": 1000,
                "sample_every": 250,
                "max_run_duration_seconds": 7200,
                "sample_prompts": ["lino_gpu_v2, a fox in snow, full shot"],
            },
        }
    )


def test_ai_toolkit_configs_for_sdxl_bf16_and_flux_fp8(tmp_path: Path) -> None:
    spec = _sample_spec(tmp_path)

    sdxl = build_ai_toolkit_config(
        spec,
        BaseModelTarget.SDXL,
        dataset_mount_path="/mnt/gcs/ds",
        output_mount_path="/mnt/gcs/out",
    )
    sdxl_proc = sdxl["config"]["process"][0]
    assert sdxl_proc["model"]["is_xl"] is True
    assert sdxl_proc["model"]["quantize"] is False
    assert sdxl_proc["train"]["dtype"] == "bf16"
    assert sdxl_proc["save"]["dtype"] == "bf16"
    assert sdxl_proc["train"]["noise_scheduler"] == "ddpm"
    assert sdxl_proc["trigger_word"] == "lino_gpu_v2"
    assert sdxl_proc["datasets"][0]["folder_path"] == "/mnt/gcs/ds"
    assert sdxl_proc["sample"]["prompts"] == ["lino_gpu_v2, a fox in snow, full shot"]

    flux = build_ai_toolkit_config(
        spec,
        BaseModelTarget.FLUX,
        dataset_mount_path="/mnt/gcs/ds",
        output_mount_path="/mnt/gcs/out",
        steps_override=50,
        sample_every_override=50,
    )
    flux_proc = flux["config"]["process"][0]
    assert flux_proc["model"]["is_flux"] is True
    assert flux_proc["model"]["quantize"] is True
    assert flux_proc["model"]["qtype"] == "qfloat8"
    assert flux_proc["train"]["noise_scheduler"] == "flowmatch"
    assert flux_proc["train"]["train_text_encoder"] is False
    assert flux_proc["train"]["gradient_checkpointing"] is True
    assert flux_proc["train"]["steps"] == 50
    assert flux_proc["sample"]["sample_every"] == 50
    assert flux["meta"]["target_precision"] == "fp8"


def test_batch_job_spec_enforces_finops_spot_l4_and_gcs_fuse(tmp_path: Path) -> None:
    spec = _sample_spec(tmp_path)
    img_uri = worker_image_uri("amazonia-sim", "europe-west4", "lora-factory")
    batch = build_batch_job_spec(
        spec,
        image_uri=img_uri,
        config_mount_paths=[
            f"{GCS_MOUNT_ROOT}/lora-factory/linocut_gpu/job/configs/ai_toolkit_sdxl.yaml"
        ],
    )

    inst = batch["allocationPolicy"]["instances"][0]
    assert inst["installGpuDrivers"] is True
    assert inst["policy"]["machineType"] == "g2-standard-8"
    assert inst["policy"]["provisioningModel"] == "SPOT"
    assert inst["policy"]["accelerators"] == [{"type": "nvidia-l4", "count": 1}]

    task_spec = batch["taskGroups"][0]["taskSpec"]
    assert task_spec["maxRunDuration"] == "7200s"
    assert task_spec["volumes"] == [
        {"gcs": {"remotePath": "amazonia-sim-runs"}, "mountPath": GCS_MOUNT_ROOT}
    ]
    container = task_spec["runnables"][0]["container"]
    assert container["imageUri"] == img_uri
    assert container["entrypoint"] == "python"
    assert container["commands"][0] == "/app/entrypoint.py"

    # Circuit breaker rejects > 14400s
    with pytest.raises(ValueError, match="maxRunDuration"):
        build_batch_job_spec(
            spec,
            image_uri=img_uri,
            config_mount_paths=["/mnt/gcs/cfg.yaml"],
            max_run_duration_override=20000,
        )


def test_dry_run_training_pipeline_and_cli_smoke_mode(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    img = Image.new("RGB", (800, 800), (235, 230, 220))
    ImageDraw.Draw(img).rectangle((150, 150, 650, 650), fill=(30, 60, 45))
    img.save(raw_dir / "sample_01.png")

    spec = _sample_spec(tmp_path)
    run_extraction(
        spec,
        base_dir=tmp_path,
        detector=lambda _im, _sp: [
            CandidateBox(BoundingBox2D(ymin=150, xmin=150, ymax=850, xmax=850), "box", 0.95)
        ],
    )

    def _cap(_im: Image.Image, _crop: CropRecord, _sp: FilterSpec) -> list[str]:
        return ["square botanical motif", "centered subject"]

    run_captioning(spec, base_dir=tmp_path, captioner=_cap, export=True)

    # 1) Programmatic dry-run smoke test (50 steps, SDXL)
    plan = run_training(spec, base_dir=tmp_path, smoke_test=True, dry_run=True, sync_gcs=False)
    assert plan.effective_steps == SMOKE_TEST_STEPS
    assert plan.max_run_duration_seconds == 1800
    assert plan.submitted is False
    assert BaseModelTarget.SDXL in plan.config_files
    assert plan.batch_job_path.is_file()

    batch_json = json.loads(plan.batch_job_path.read_text(encoding="utf-8"))
    assert batch_json["taskGroups"][0]["taskSpec"]["maxRunDuration"] == "1800s"

    # 2) CLI `train --smoke-test --dry-run --no-sync`
    spec_yaml = tmp_path / "linocut_gpu.yaml"
    spec_yaml.write_text(yaml.safe_dump(spec.model_dump(mode="json"), sort_keys=False))
    runner = CliRunner()
    res = runner.invoke(app, ["train", str(spec_yaml), "--smoke-test", "--dry-run", "--no-sync"])
    assert res.exit_code == 0, res.output
    assert "DRY-RUN READY" in res.stdout
    assert "50 steps" in res.stdout


def test_docker_and_cloudbuild_files_obey_remote_build_governance() -> None:
    dockerfile = (REPO_ROOT / "docker" / "Dockerfile").read_text(encoding="utf-8")
    cloudbuild = yaml.safe_load((REPO_ROOT / "docker" / "cloudbuild.yaml").read_text("utf-8"))

    assert DEFAULT_AI_TOOLKIT_COMMIT in dockerfile
    assert "ostris/ai-toolkit" in dockerfile
    assert "entrypoint.py" in dockerfile
    assert cloudbuild["options"]["machineType"] == "E2_HIGHCPU_8"
    assert cloudbuild["images"] == ["${_IMAGE_URI}"]


def test_gcs_raw_images_sync_and_pull_outputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import lora_factory.extract as extract_mod
    import lora_factory.train as train_mod

    spec = _sample_spec(tmp_path).model_copy(
        update={"raw_images_dir": "gs://amazonia-sim-runs/lora-factory/inbox/linocut_gpu"}
    )

    def _fake_sync_raw(_gcs_uri: str, cache_dir: Path) -> Path:
        cache_dir.mkdir(parents=True, exist_ok=True)
        im = Image.new("RGB", (640, 640), (235, 230, 220))
        im.save(cache_dir / "from_gcs.png")
        return cache_dir

    monkeypatch.setattr(extract_mod, "sync_gcs_raw_images", _fake_sync_raw)
    manifest = run_extraction(spec, base_dir=tmp_path, detector=lambda _im, _sp: [])
    assert [s.filename for s in manifest.source_images] == ["from_gcs.png"]

    def _fake_gcloud(args: list[str], timeout: int = 180) -> tuple[int, str, str]:
        _ = timeout
        if args[:2] == ["storage", "ls"]:
            return (
                0,
                "gs://amazonia-sim-runs/lora-factory/linocut_gpu/lf-train-01/\n"
                "gs://amazonia-sim-runs/lora-factory/linocut_gpu/lf-train-02/\n",
                "",
            )
        if args[:2] == ["storage", "rsync"]:
            dest = Path(args[-1])
            model_dir = dest / "linocut_gpu_sdxl"
            (model_dir / "samples").mkdir(parents=True, exist_ok=True)
            (model_dir / "linocut_gpu_sdxl.safetensors").write_bytes(b"fake-weights")
            (model_dir / "samples" / "step50.jpg").write_bytes(b"fake-jpg")
            return 0, "", ""
        return 1, "", "unexpected command"

    monkeypatch.setattr(train_mod, "_run_gcloud", _fake_gcloud)
    res = train_mod.pull_training_outputs(spec, base_dir=tmp_path)
    assert res.job_id == "lf-train-02"
    assert len(res.safetensors_files) == 1
    assert res.safetensors_files[0].name == "linocut_gpu_sdxl.safetensors"
    assert len(res.sample_images) == 1
    assert "console.cloud.google.com/storage/browser" in res.console_url
