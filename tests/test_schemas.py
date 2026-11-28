"""Unit tests for Pydantic v2 domain contracts and FinOps guardrails."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from lora_factory.cli import app
from lora_factory.schemas import (
    BaseModelTarget,
    BoundingBox2D,
    FilterMode,
    FilterSpec,
    load_spec,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _base_spec_payload() -> dict:
    return {
        "name": "linocut_noir",
        "mode": "style_filter",
        "trigger_word": "lino_v2",
        "raw_images_dir": "data/raw/linocut_noir",
    }


def test_filter_spec_defaults_enforce_finops_invariants() -> None:
    spec = FilterSpec.model_validate(_base_spec_payload())
    assert spec.mode is FilterMode.STYLE_FILTER
    assert spec.training.provisioning_model == "SPOT"
    assert spec.training.machine_type == "g2-standard-8"
    assert spec.training.accelerator_type == "nvidia-l4"
    assert spec.training.accelerator_count == 1
    assert spec.training.engine == "ai-toolkit"
    assert spec.training.sdxl_dtype == "bf16"
    assert spec.training.flux_dtype == "fp8"
    assert spec.training.max_run_duration_seconds <= 14400
    assert spec.captioning.leak_frequency_threshold == pytest.approx(0.35)


@pytest.mark.parametrize(
    ("override_key", "override_val"),
    [
        ("provisioning_model", "STANDARD"),
        ("machine_type", "a2-highgpu-1g"),
        ("accelerator_type", "nvidia-tesla-a100"),
        ("accelerator_count", 2),
        ("max_run_duration_seconds", 86400),
        ("engine", "kohya"),
        ("sdxl_dtype", "fp32"),
        ("flux_dtype", "bf16"),
    ],
)
def test_training_finops_guardrails_reject_unsafe_values(
    override_key: str,
    override_val: object,
) -> None:
    payload = _base_spec_payload()
    payload["training"] = {override_key: override_val}
    with pytest.raises(ValidationError):
        FilterSpec.model_validate(payload)


def test_unknown_yaml_keys_are_forbidden() -> None:
    payload = _base_spec_payload()
    payload["unknown_typo_field"] = True
    with pytest.raises(ValidationError):
        FilterSpec.model_validate(payload)


def test_bucket_ratio_validation() -> None:
    payload = _base_spec_payload()
    payload["extraction"] = {"bucket_ratios": ["1:1", "invalid_ratio"]}
    with pytest.raises(ValidationError):
        FilterSpec.model_validate(payload)


def test_bounding_box_iou_and_pixels() -> None:
    a = BoundingBox2D.from_gemini_box([0, 0, 500, 500])
    b = BoundingBox2D.from_gemini_box([250, 250, 750, 750])
    c = BoundingBox2D.from_gemini_box([600, 600, 900, 900])

    assert a.iou(a) == pytest.approx(1.0)
    assert a.iou(c) == pytest.approx(0.0)
    assert a.iou(b) == pytest.approx(1.0 / 7.0)
    assert a.to_pixels(1000, 2000) == (0, 0, 500, 1000)

    with pytest.raises(ValidationError):
        BoundingBox2D(ymin=500, xmin=0, ymax=500, xmax=200)


def test_example_style_spec_loads_and_cli_validates() -> None:
    spec_path = REPO_ROOT / "specs" / "example_style.yaml"
    spec = load_spec(spec_path)
    assert spec.mode is FilterMode.STYLE_FILTER
    assert BaseModelTarget.SDXL in spec.training.targets

    runner = CliRunner()
    result = runner.invoke(app, ["validate", str(spec_path)])
    assert result.exit_code == 0
    assert "VALID SPEC" in result.stdout
