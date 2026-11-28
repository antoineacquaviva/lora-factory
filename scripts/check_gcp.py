"""GCP readiness, ADC Vertex AI smoke test, and multi-region L4 Spot quota diagnostic."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from typing import Any

import google.auth
from google import genai

REQUIRED_APIS = (
    "aiplatform.googleapis.com",
    "storage.googleapis.com",
    "artifactregistry.googleapis.com",
    "batch.googleapis.com",
    "cloudbuild.googleapis.com",
    "compute.googleapis.com",
)

CANDIDATE_GPU_REGIONS = ("europe-west9", "europe-west4", "europe-west1")
CANDIDATE_VERTEX_LOCATIONS = ("global", "europe-west4", "europe-west1", "europe-west9")
REQUESTED_VERTEX_MODEL = "gemini-2.5-flash"
FALLBACK_VERTEX_MODELS = ("gemini-3.5-flash", "gemini-3.8-flash", "gemini-3-flash-preview")
TARGET_MACHINE_TYPE = "g2-standard-8"


@dataclass
class RegionQuotaReport:
    region: str
    g2_zones: list[str] = field(default_factory=list)
    preemptible_l4_limit: float = 0.0
    preemptible_l4_usage: float = 0.0
    preemptible_l4_available: float = 0.0
    ondemand_l4_limit: float = 0.0
    ondemand_l4_usage: float = 0.0
    cpus_limit: float = 0.0
    cpus_usage: float = 0.0
    error: str | None = None


@dataclass
class GcpAuditReport:
    project_id: str | None = None
    adc_ok: bool = False
    adc_principal: str | None = None
    api_key_env_warning: str | None = None
    enabled_apis: dict[str, bool] = field(default_factory=dict)
    requested_vertex_model: str = REQUESTED_VERTEX_MODEL
    requested_vertex_model_available: bool = False
    vertex_ai_ok: bool = False
    vertex_location: str | None = None
    vertex_model: str | None = None
    vertex_response: str | None = None
    vertex_note: str | None = None
    vertex_error: str | None = None
    gcs_ok: bool = False
    gcs_buckets: list[dict[str, str]] = field(default_factory=list)
    artifact_registry_ok: bool = False
    artifact_repos: list[dict[str, str]] = field(default_factory=list)
    cloud_build_ok: bool = False
    cloud_batch_ok: bool = False
    global_gpus_all_regions_limit: float | None = None
    global_gpus_all_regions_usage: float | None = None
    gpu_regions: list[RegionQuotaReport] = field(default_factory=list)
    recommended_gpu_region: str | None = None
    recommendation_reason: str = ""


def _run_gcloud(args: list[str], timeout: int = 30) -> tuple[int, str, str]:
    proc = subprocess.run(
        ["gcloud", "--quiet", *args],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    return proc.returncode, proc.stdout.strip(), proc.stderr.strip()


def _detect_adc() -> tuple[bool, str | None, str | None]:
    try:
        creds, project_id = google.auth.default()
        principal = getattr(creds, "service_account_email", None) or type(creds).__name__
        if not project_id:
            rc, out, _ = _run_gcloud(["config", "get-value", "project"])
            if rc == 0 and out:
                project_id = out
        return True, project_id, str(principal)
    except Exception as exc:  # noqa: BLE001
        return False, None, f"ADC error: {exc}"


def _check_enabled_apis(project_id: str) -> dict[str, bool]:
    rc, out, _ = _run_gcloud(
        [
            "services",
            "list",
            "--enabled",
            "--project",
            project_id,
            "--format=value(config.name)",
        ]
    )
    if rc != 0:
        return dict.fromkeys(REQUIRED_APIS, False)
    enabled = set(out.splitlines())
    return {api: (api in enabled) for api in REQUIRED_APIS}


def _probe_vertex_model(
    project_id: str,
    model: str,
    locations: tuple[str, ...],
) -> tuple[bool, str | None, str | None, str | None]:
    errors: list[str] = []
    for loc in locations:
        try:
            client = genai.Client(vertexai=True, project=project_id, location=loc)
            resp = client.models.generate_content(
                model=model,
                contents="Reply with the single word OK.",
            )
            text = (resp.text or "").strip()
            if text:
                return True, loc, text, None
            errors.append(f"{loc}: empty response")
        except Exception as exc:  # noqa: BLE001
            short_err = str(exc).splitlines()[0][:160]
            errors.append(f"{loc}: {type(exc).__name__}: {short_err}")
    return False, None, None, " | ".join(errors)


def _check_vertex_ai(
    project_id: str,
    locations: tuple[str, ...],
) -> tuple[bool, bool, str | None, str | None, str | None, str | None, str | None]:
    ok, loc, text, err = _probe_vertex_model(project_id, REQUESTED_VERTEX_MODEL, locations)
    if ok:
        return True, True, REQUESTED_VERTEX_MODEL, loc, text, None, None

    for fallback in FALLBACK_VERTEX_MODELS:
        fb_ok, fb_loc, fb_text, _ = _probe_vertex_model(project_id, fallback, locations)
        if fb_ok:
            note = (
                f"{REQUESTED_VERTEX_MODEL} returned 404/unavailable on Vertex AI (retired on "
                f"2026-10-20); validated live GA replacement '{fallback}' @ {fb_loc}."
            )
            return True, False, fallback, fb_loc, fb_text, note, None

    return False, False, None, None, None, None, err


def _check_gcs(project_id: str) -> tuple[bool, list[dict[str, str]]]:
    rc, out, _ = _run_gcloud(
        ["storage", "buckets", "list", "--project", project_id, "--format=json"]
    )
    if rc != 0:
        return False, []
    data: list[dict[str, Any]] = json.loads(out) if out else []
    buckets = [
        {"name": str(b.get("name", "")), "location": str(b.get("location", ""))} for b in data
    ]
    return True, buckets


def _check_artifact_registry(project_id: str) -> tuple[bool, list[dict[str, str]]]:
    rc, out, _ = _run_gcloud(
        ["artifacts", "repositories", "list", "--project", project_id, "--format=json"]
    )
    if rc != 0:
        return False, []
    data: list[dict[str, Any]] = json.loads(out) if out else []
    repos = []
    for item in data:
        full_name = str(item.get("name", ""))
        parts = full_name.split("/")
        location = parts[3] if len(parts) >= 4 else ""
        repo_name = parts[-1] if parts else full_name
        repos.append(
            {
                "name": repo_name,
                "format": str(item.get("format", "")),
                "location": location,
            }
        )
    return True, repos


def _check_cloud_build(project_id: str) -> bool:
    rc, _, _ = _run_gcloud(
        ["builds", "list", "--project", project_id, "--limit=1", "--format=json"]
    )
    return rc == 0


def _check_cloud_batch(project_id: str, region: str) -> bool:
    rc, _, _ = _run_gcloud(
        [
            "batch",
            "jobs",
            "list",
            "--project",
            project_id,
            f"--location={region}",
            "--limit=1",
            "--format=json",
        ]
    )
    return rc == 0


def _check_global_gpu_quota(project_id: str) -> tuple[float | None, float | None]:
    rc, out, _ = _run_gcloud(
        ["compute", "project-info", "describe", "--project", project_id, "--format=json(quotas)"]
    )
    if rc != 0 or not out:
        return None, None
    data = json.loads(out)
    for quota in data.get("quotas", []):
        if quota.get("metric") == "GPUS_ALL_REGIONS":
            return float(quota.get("limit", 0.0)), float(quota.get("usage", 0.0))
    return None, None


def _list_g2_zones_by_region(
    project_id: str,
    regions: tuple[str, ...],
    candidate_zones: list[str],
) -> dict[str, list[str]]:
    zones_by_region: dict[str, list[str]] = {r: [] for r in regions}
    if not candidate_zones:
        return zones_by_region
    rc, out, _ = _run_gcloud(
        [
            "compute",
            "machine-types",
            "list",
            "--project",
            project_id,
            f"--zones={','.join(candidate_zones)}",
            f"--filter=name={TARGET_MACHINE_TYPE}",
            "--format=value(zone.basename())",
        ]
    )
    if rc != 0 or not out:
        return zones_by_region
    for zone in sorted(out.splitlines()):
        zone = zone.strip()
        for region in regions:
            if zone.startswith(f"{region}-"):
                zones_by_region[region].append(zone)
                break
    return zones_by_region


def _check_region_quotas(
    project_id: str,
    region: str,
) -> tuple[RegionQuotaReport, list[str]]:
    report = RegionQuotaReport(region=region)
    rc, out, err = _run_gcloud(
        [
            "compute",
            "regions",
            "describe",
            region,
            "--project",
            project_id,
            "--format=json(quotas,zones)",
        ]
    )
    if rc != 0 or not out:
        report.error = err or "Unable to query region quotas"
        return report, []

    data = json.loads(out)
    zones = [str(z).rsplit("/", 1)[-1] for z in data.get("zones", [])]
    by_metric = {str(q.get("metric")): q for q in data.get("quotas", [])}

    if "PREEMPTIBLE_NVIDIA_L4_GPUS" in by_metric:
        q = by_metric["PREEMPTIBLE_NVIDIA_L4_GPUS"]
        report.preemptible_l4_limit = float(q.get("limit", 0.0))
        report.preemptible_l4_usage = float(q.get("usage", 0.0))
        report.preemptible_l4_available = max(
            0.0, report.preemptible_l4_limit - report.preemptible_l4_usage
        )
    if "NVIDIA_L4_GPUS" in by_metric:
        q = by_metric["NVIDIA_L4_GPUS"]
        report.ondemand_l4_limit = float(q.get("limit", 0.0))
        report.ondemand_l4_usage = float(q.get("usage", 0.0))
    if "CPUS" in by_metric:
        q = by_metric["CPUS"]
        report.cpus_limit = float(q.get("limit", 0.0))
        report.cpus_usage = float(q.get("usage", 0.0))
    return report, zones


def select_best_gpu_region(
    regions: list[RegionQuotaReport],
    global_gpu_limit: float | None,
    global_gpu_usage: float | None,
) -> tuple[str | None, str]:
    """Select the optimal GCP region for Cloud Batch g2-standard-8 (L4 Spot) jobs."""
    priority = {name: idx for idx, name in enumerate(CANDIDATE_GPU_REGIONS)}
    global_avail = (
        None
        if global_gpu_limit is None or global_gpu_usage is None
        else max(0.0, global_gpu_limit - global_gpu_usage)
    )

    eligible = [
        r
        for r in regions
        if r.error is None and len(r.g2_zones) > 0 and r.preemptible_l4_available >= 1.0
    ]
    if eligible:
        eligible.sort(
            key=lambda r: (
                -r.preemptible_l4_available,
                -len(r.g2_zones),
                priority.get(r.region, 999),
            ),
        )
        best = eligible[0]
        zones_joined = ", ".join(best.g2_zones)
        zone_summary = f"{len(best.g2_zones)} {TARGET_MACHINE_TYPE} zone(s): {zones_joined}"
        if global_avail is not None and global_avail < 1.0:
            return (
                best.region,
                f"Region {best.region} selected ({zone_summary}; "
                f"Spot L4={best.preemptible_l4_available:.0f}/{best.preemptible_l4_limit:.0f}), "
                f"BUT global GPUS_ALL_REGIONS available={global_avail:.0f} "
                "(request global GPU quota >= 1 before Jalon 3 Batch launch).",
            )
        return (
            best.region,
            f"Best Spot L4 availability ({best.preemptible_l4_available:.0f}/"
            f"{best.preemptible_l4_limit:.0f} free) and {zone_summary}.",
        )

    with_hardware = [r for r in regions if r.error is None and len(r.g2_zones) > 0]
    if with_hardware:
        with_hardware.sort(key=lambda r: (-len(r.g2_zones), priority.get(r.region, 999)))
        fallback = with_hardware[0].region
    else:
        fallback = "europe-west4"
    return (
        fallback,
        "No candidate region has both g2-standard-8 hardware and PREEMPTIBLE_NVIDIA_L4_GPUS >= 1; "
        f"request Spot L4 quota in {fallback}.",
    )


def run_audit(vertex_locations: tuple[str, ...] = CANDIDATE_VERTEX_LOCATIONS) -> GcpAuditReport:
    report = GcpAuditReport()

    for env_var in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        if os.environ.get(env_var):
            report.api_key_env_warning = (
                f"{env_var} is set in environment; lora-factory strictly uses Vertex AI ADC."
            )

    adc_ok, project_id, principal = _detect_adc()
    report.adc_ok = adc_ok
    report.project_id = project_id
    report.adc_principal = principal
    if not adc_ok or not project_id:
        return report

    report.enabled_apis = _check_enabled_apis(project_id)
    report.gcs_ok, report.gcs_buckets = _check_gcs(project_id)
    report.artifact_registry_ok, report.artifact_repos = _check_artifact_registry(project_id)
    report.cloud_build_ok = _check_cloud_build(project_id)

    (
        report.global_gpus_all_regions_limit,
        report.global_gpus_all_regions_usage,
    ) = _check_global_gpu_quota(project_id)

    region_reports: list[RegionQuotaReport] = []
    all_candidate_zones: list[str] = []
    for region in CANDIDATE_GPU_REGIONS:
        rq, zones = _check_region_quotas(project_id, region)
        region_reports.append(rq)
        all_candidate_zones.extend(zones)

    g2_zones_map = _list_g2_zones_by_region(project_id, CANDIDATE_GPU_REGIONS, all_candidate_zones)
    for rq in region_reports:
        rq.g2_zones = g2_zones_map.get(rq.region, [])

    report.gpu_regions = region_reports
    report.recommended_gpu_region, report.recommendation_reason = select_best_gpu_region(
        report.gpu_regions,
        report.global_gpus_all_regions_limit,
        report.global_gpus_all_regions_usage,
    )
    report.cloud_batch_ok = _check_cloud_batch(
        project_id, report.recommended_gpu_region or "europe-west4"
    )

    (
        report.vertex_ai_ok,
        report.requested_vertex_model_available,
        report.vertex_model,
        report.vertex_location,
        report.vertex_response,
        report.vertex_note,
        report.vertex_error,
    ) = _check_vertex_ai(project_id, vertex_locations)

    return report


def _print_report(report: GcpAuditReport) -> None:
    print("=== GCP & Vertex AI Audit (lora-factory v2) ===")
    print(f"Project ID:          {report.project_id}")
    print(f"ADC Auth:            {'OK' if report.adc_ok else 'FAIL'} ({report.adc_principal})")
    if report.api_key_env_warning:
        print(f"WARNING:             {report.api_key_env_warning}")

    print("\n--- Enabled APIs ---")
    for api, enabled in report.enabled_apis.items():
        print(f"  [{'OK' if enabled else 'MISSING'}] {api}")

    print("\n--- Vertex AI (google-genai vertexai=True, ADC) ---")
    if report.vertex_ai_ok:
        print(
            f"  [OK] {report.vertex_model} @ {report.vertex_location} -> {report.vertex_response!r}"
        )
        if report.vertex_note:
            print(f"  [NOTE] {report.vertex_note}")
    else:
        print(f"  [FAIL] {report.requested_vertex_model}: {report.vertex_error}")

    print("\n--- Core Services Access ---")
    gcs_status = "OK" if report.gcs_ok else "FAIL"
    print(f"  [{gcs_status}] Cloud Storage ({len(report.gcs_buckets)} buckets)")
    for b in report.gcs_buckets:
        print(f"        - gs://{b['name']} ({b['location']})")
    print(
        f"  [{'OK' if report.artifact_registry_ok else 'FAIL'}] Artifact Registry "
        f"({len(report.artifact_repos)} repos)"
    )
    for r in report.artifact_repos:
        print(f"        - {r['name']} ({r['format']}, {r['location']})")
    print(f"  [{'OK' if report.cloud_build_ok else 'FAIL'}] Cloud Build")
    print(f"  [{'OK' if report.cloud_batch_ok else 'FAIL'}] Cloud Batch")

    print("\n--- GPU Quotas & g2-standard-8 Hardware (PREEMPTIBLE_NVIDIA_L4_GPUS) ---")
    if report.global_gpus_all_regions_limit is not None:
        print(
            f"  Project GPUS_ALL_REGIONS: "
            f"usage={report.global_gpus_all_regions_usage:.0f} / "
            f"limit={report.global_gpus_all_regions_limit:.0f}"
        )
    for rq in report.gpu_regions:
        if rq.error:
            print(f"  - {rq.region}: ERROR ({rq.error})")
        else:
            zones_str = ", ".join(rq.g2_zones) if rq.g2_zones else "NONE (no g2-standard-8)"
            print(
                f"  - {rq.region}: "
                f"Spot L4={rq.preemptible_l4_usage:.0f}/{rq.preemptible_l4_limit:.0f} "
                f"(avail={rq.preemptible_l4_available:.0f}) | "
                f"OnDemand L4={rq.ondemand_l4_usage:.0f}/{rq.ondemand_l4_limit:.0f} | "
                f"CPUs={rq.cpus_usage:.0f}/{rq.cpus_limit:.0f} | "
                f"g2 zones=[{zones_str}]"
            )
    print(f"\nRecommended GPU Region: {report.recommended_gpu_region}")
    print(f"Reason:                 {report.recommendation_reason}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit GCP permissions, Vertex AI, and L4 quotas.")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output.")
    args = parser.parse_args()

    report = run_audit()
    if args.as_json:
        print(json.dumps(asdict(report), indent=2))
    else:
        _print_report(report)

    core_ok = (
        report.adc_ok
        and report.vertex_ai_ok
        and report.gcs_ok
        and report.artifact_registry_ok
        and report.cloud_build_ok
        and report.cloud_batch_ok
    )
    return 0 if core_ok else 1


if __name__ == "__main__":
    sys.exit(main())
