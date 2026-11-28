"""Offline unit tests for GCP GPU region selection logic."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_check_gcp_module():
    spec = importlib.util.spec_from_file_location(
        "check_gcp", REPO_ROOT / "scripts" / "check_gcp.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_select_best_gpu_region_skips_region_without_g2_hardware() -> None:
    mod = _load_check_gcp_module()
    regions = [
        mod.RegionQuotaReport(
            region="europe-west9",
            g2_zones=[],
            preemptible_l4_limit=1.0,
            preemptible_l4_usage=0.0,
            preemptible_l4_available=1.0,
        ),
        mod.RegionQuotaReport(
            region="europe-west4",
            g2_zones=["europe-west4-a", "europe-west4-b", "europe-west4-c"],
            preemptible_l4_limit=1.0,
            preemptible_l4_usage=0.0,
            preemptible_l4_available=1.0,
        ),
        mod.RegionQuotaReport(
            region="europe-west1",
            g2_zones=["europe-west1-b", "europe-west1-c"],
            preemptible_l4_limit=1.0,
            preemptible_l4_usage=0.0,
            preemptible_l4_available=1.0,
        ),
    ]
    best, reason = mod.select_best_gpu_region(regions, global_gpu_limit=0.0, global_gpu_usage=0.0)
    assert best == "europe-west4"
    assert "GPUS_ALL_REGIONS" in reason


def test_select_best_gpu_region_prefers_higher_available_quota() -> None:
    mod = _load_check_gcp_module()
    regions = [
        mod.RegionQuotaReport(
            region="europe-west4",
            g2_zones=["europe-west4-a", "europe-west4-b", "europe-west4-c"],
            preemptible_l4_limit=1.0,
            preemptible_l4_usage=0.0,
            preemptible_l4_available=1.0,
        ),
        mod.RegionQuotaReport(
            region="europe-west1",
            g2_zones=["europe-west1-b", "europe-west1-c"],
            preemptible_l4_limit=4.0,
            preemptible_l4_usage=0.0,
            preemptible_l4_available=4.0,
        ),
    ]
    best, reason = mod.select_best_gpu_region(regions, global_gpu_limit=4.0, global_gpu_usage=0.0)
    assert best == "europe-west1"
    assert "4/4 free" in reason
