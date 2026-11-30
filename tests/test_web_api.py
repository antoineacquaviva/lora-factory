"""Offline unit tests for the Cloud Run pure-WSGI studio orchestrator (`web_api`)."""

from __future__ import annotations

import io
import json
import shutil
import urllib.parse
from pathlib import Path
from typing import Any

import yaml
from PIL import Image, ImageDraw

from lora_factory.schemas import CropRecord, FilterSpec
from lora_factory.train import GCS_MOUNT_ROOT
from web_api.app import LoraStudioApp, sanitize_upload_filename


class FakeGcpRestClient:
    """In-memory mock for GCS + Cloud Batch REST calls (100% offline & deterministic)."""

    def __init__(self, project_id: str = "amazonia-sim") -> None:
        self.project_id = project_id
        self.objects: dict[tuple[str, str], tuple[bytes, str]] = {}
        self.jobs: dict[str, dict[str, Any]] = {}

    def seed_object(
        self,
        bucket: str,
        name: str,
        payload: bytes,
        content_type: str = "application/octet-stream",
    ) -> None:
        self.objects[(bucket, name)] = (payload, content_type)

    def gcs_list_objects(self, bucket: str, prefix: str) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        for (b, name), (data, _) in sorted(self.objects.items()):
            if b == bucket and name.startswith(prefix):
                results.append({"name": name, "size": str(len(data))})
        return results

    def gcs_upload_bytes(
        self,
        bucket: str,
        object_name: str,
        data: bytes,
        *,
        content_type: str = "application/octet-stream",
    ) -> dict[str, Any]:
        self.objects[(bucket, object_name)] = (data, content_type)
        return {"name": object_name, "size": str(len(data))}

    def gcs_copy_object(
        self,
        src_bucket: str,
        src_object: str,
        dst_bucket: str,
        dst_object: str,
    ) -> dict[str, Any]:
        found = self.objects.get((src_bucket, src_object))
        if found is None:
            raise KeyError(f"Source object missing: {src_bucket}/{src_object}")
        self.objects[(dst_bucket, dst_object)] = found
        return {"name": dst_object, "size": str(len(found[0]))}

    def gcs_download_bytes(self, bucket: str, object_name: str) -> tuple[bytes, str] | None:
        return self.objects.get((bucket, object_name))

    def gcs_download_json(self, bucket: str, object_name: str) -> dict[str, Any] | None:
        res = self.gcs_download_bytes(bucket, object_name)
        if res is None:
            return None
        return dict(json.loads(res[0].decode("utf-8")))

    def batch_submit_job(
        self,
        region: str,
        job_id: str,
        job_spec: dict[str, Any],
    ) -> dict[str, Any]:
        record = {
            "name": f"projects/{self.project_id}/locations/{region}/jobs/{job_id}",
            "createTime": "2026-11-28T22:00:00Z",
            "updateTime": "2026-11-28T22:00:01Z",
            "labels": job_spec.get("labels", {}),
            "taskGroups": job_spec["taskGroups"],
            "allocationPolicy": job_spec["allocationPolicy"],
            "status": {
                "state": "QUEUED",
                "statusEvents": [
                    {
                        "eventTime": "2026-11-28T22:00:00Z",
                        "type": "STATUS_CHANGED",
                        "description": "Job queued",
                    }
                ],
            },
        }
        self.jobs[job_id] = record
        return record

    def batch_get_job(self, region: str, job_id: str) -> dict[str, Any] | None:
        job = self.jobs.get(job_id)
        if job is None:
            return None
        if f"/locations/{region}/jobs/" not in str(job.get("name", "")):
            return None
        return job

    def batch_list_jobs(self, region: str, *, page_size: int = 50) -> list[dict[str, Any]]:
        _ = page_size
        return [
            j for j in self.jobs.values() if f"/locations/{region}/jobs/" in str(j.get("name", ""))
        ]

    def batch_delete_job(self, region: str, job_id: str) -> dict[str, Any]:
        job = self.batch_get_job(region, job_id)
        if job is None:
            return {}
        job["status"]["state"] = "DELETION_IN_PROGRESS"
        return {"name": job["name"], "done": False}


def _wsgi_call(
    app: LoraStudioApp,
    method: str,
    path_and_query: str,
    *,
    body: bytes = b"",
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    parsed = urllib.parse.urlsplit(path_and_query)
    environ: dict[str, Any] = {
        "REQUEST_METHOD": method,
        "PATH_INFO": parsed.path,
        "QUERY_STRING": parsed.query,
        "CONTENT_LENGTH": str(len(body)),
        "HTTP_HOST": "lora-factory-api.run.app",
        "wsgi.url_scheme": "https",
        "wsgi.input": io.BytesIO(body),
    }
    for k, v in (headers or {}).items():
        key = (
            "CONTENT_TYPE" if k.lower() == "content-type" else f"HTTP_{k.upper().replace('-', '_')}"
        )
        environ[key] = v

    captured_status = ""
    captured_headers: list[tuple[str, str]] = []

    def _start_response(status: str, resp_headers: list[tuple[str, str]]) -> None:
        nonlocal captured_status, captured_headers
        captured_status = status
        captured_headers = resp_headers

    chunks = list(app(environ, _start_response))
    status_code = int(captured_status.split(" ", 1)[0])
    return status_code, dict(captured_headers), b"".join(chunks)


def _sample_png_bytes() -> bytes:
    img = Image.new("RGB", (640, 480), (190, 210, 200))
    ImageDraw.Draw(img).rectangle((120, 80, 520, 400), fill=(30, 90, 60))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_app() -> tuple[LoraStudioApp, FakeGcpRestClient]:
    gcp = FakeGcpRestClient()
    gcp.seed_object(
        "amazonia-sim-runs",
        "lora-factory/amazonia_tribal/lf-train-amazonia-tribal-20261128-133809/"
        "output/amazonia_tribal_sdxl/amazonia_tribal_sdxl.safetensors",
        b"lora-v1-final",
    )
    gcp.seed_object(
        "amazonia-sim-runs",
        "lora-factory/amazonia_tribal/lf-train-amazonia-tribal-20261128-133809/"
        "output/amazonia_tribal_sdxl/amazonia_tribal_sdxl_000001500.safetensors",
        b"lora-v1-1500",
    )
    gcp.seed_object(
        "amazonia-sim-runs",
        "lora-factory/amazonia_tribal_graphic/lf-train-amazonia-tribal-graphic-20261128-164339/"
        "output/amazonia_tribal_graphic_sdxl/amazonia_tribal_graphic_sdxl.safetensors",
        b"lora-v2-final",
    )

    def _fake_describer_factory(_spec: FilterSpec, _proj: str):
        def _desc(_im: Image.Image, _crop: CropRecord, _sp: FilterSpec) -> list[str]:
            return ["tribal painting", "green rectangle", "calm forest"]

        return _desc

    app = LoraStudioApp(
        specs_dir=Path(__file__).resolve().parent.parent / "specs",
        gcp=gcp,
        access_token="super-secret-test-token",
        allowed_origins=("https://antoineacquaviva.github.io",),
        describer_factory=_fake_describer_factory,
    )
    return app, gcp


def test_auth_cors_and_filters_discovery() -> None:
    app, _ = _make_app()

    code, _, raw = _wsgi_call(app, "GET", "/api/health")
    assert code == 200
    assert json.loads(raw)["status"] == "ok"

    code, hdrs, _ = _wsgi_call(
        app, "OPTIONS", "/api/filters", headers={"Origin": "https://antoineacquaviva.github.io"}
    )
    assert code == 204
    assert hdrs.get("Access-Control-Allow-Origin") == "https://antoineacquaviva.github.io"

    code, hdrs_bad, _ = _wsgi_call(
        app, "OPTIONS", "/api/filters", headers={"Origin": "https://evil.example.com"}
    )
    assert code == 204
    assert "Access-Control-Allow-Origin" not in hdrs_bad

    code, _, _ = _wsgi_call(app, "GET", "/api/filters")
    assert code == 401
    code, _, _ = _wsgi_call(
        app, "GET", "/api/filters", headers={"Authorization": "Bearer wrong-token"}
    )
    assert code == 401

    auth = {"Authorization": "Bearer super-secret-test-token"}
    code, _, raw = _wsgi_call(app, "GET", "/api/filters", headers=auth)
    assert code == 200
    data = json.loads(raw)
    names = [f["name"] for f in data["filters"]]
    assert names == ["amazonia_tribal", "amazonia_tribal_graphic"]
    assert data["filters"][0]["level_label"] == "Niveau 1"
    assert data["filters"][1]["level_label"] == "Niveau 2"
    assert data["filters"][0]["proposals_count"] == 4
    assert data["filters"][1]["proposals_count"] == 4
    assert len(data["filters"][0]["defaults"]["controlnet_canny"]["strengths"]) == 4
    assert len(data["filters"][1]["defaults"]["controlnet_canny"]["strengths"]) == 4
    assert data["filters"][0]["checkpoints"][0]["is_final"] is True
    assert len(data["filters"][0]["checkpoints"]) == 2

    # Declared universes expose Amazonia Tribal (ready) + Dessins animés (coming soon)
    uni_by_id = {u["id"]: u for u in data["universes"]}
    assert list(uni_by_id) == ["amazonia", "dessins_animes"]
    assert uni_by_id["amazonia"]["ready"] is True
    assert len(uni_by_id["amazonia"]["filters"]) == 2
    assert uni_by_id["dessins_animes"]["title"] == "Dessins animés"
    assert uni_by_id["dessins_animes"]["ready"] is False
    assert uni_by_id["dessins_animes"]["filters"] == []


def test_end_to_end_upload_submit_poll_and_signed_media() -> None:
    app, gcp = _make_app()
    auth = {"Authorization": "Bearer super-secret-test-token"}

    code, _, raw = _wsgi_call(
        app,
        "POST",
        "/api/jobs",
        body=json.dumps({"filter": "amazonia_tribal_graphic"}).encode(),
        headers={**auth, "Content-Type": "application/json"},
    )
    assert code == 201
    created = json.loads(raw)
    job_id = created["job_id"]
    spec_name = created["spec_name"]
    assert spec_name == "amazonia_tribal_graphic"

    code, _, _ = _wsgi_call(
        app,
        "POST",
        f"/api/jobs/{spec_name}/{job_id}/inputs?filename=bad.png",
        body=b"not-a-real-image",
        headers=auth,
    )
    assert code == 400

    png_bytes = _sample_png_bytes()
    code, _, raw = _wsgi_call(
        app,
        "POST",
        f"/api/jobs/{spec_name}/{job_id}/inputs?filename=Ma%20Photo%20Test.png",
        body=png_bytes,
        headers={**auth, "Content-Type": "image/png"},
    )
    assert code == 201
    uploaded = json.loads(raw)
    assert uploaded["filename"] == "Ma_Photo_Test.png"
    assert uploaded["width"] == 640 and uploaded["height"] == 480

    submit_body = {
        "mode": "controlnet_canny",
        "strengths": [0.35, 0.50],
        "lora_scale": 1.2,
        "num_inference_steps": 28,
        "guidance_scale": 7.5,
        "control_guidance_end": 0.8,
        "canny_low_threshold": 60,
        "canny_high_threshold": 160,
        "auto_prompt": True,
        "seed": 123,
    }
    code, _, raw = _wsgi_call(
        app,
        "POST",
        f"/api/jobs/{spec_name}/{job_id}/submit",
        body=json.dumps(submit_body).encode(),
        headers={**auth, "Content-Type": "application/json"},
    )
    assert code == 202, raw.decode()
    submitted = json.loads(raw)
    assert submitted["state"] == "QUEUED"
    assert submitted["input_count"] == 1
    assert "tribal" not in submitted["items"][0]["prompt"]
    assert submitted["items"][0]["prompt"].startswith("amazonia_graphic_v1, green rectangle")

    batch_job = gcp.jobs[job_id]
    policy = batch_job["allocationPolicy"]["instances"][0]["policy"]
    assert policy["machineType"] == "g2-standard-8"
    assert policy["provisioningModel"] == "SPOT"
    assert policy["accelerators"] == [{"type": "nvidia-l4", "count": 1}]
    assert batch_job["taskGroups"][0]["taskSpec"]["volumes"][0]["mountPath"] == GCS_MOUNT_ROOT

    rel_base = f"lora-factory/{spec_name}/apply/{job_id}"
    gcp.seed_object(
        "amazonia-sim-runs", f"{rel_base}/outputs/originals/Ma_Photo_Test.png", png_bytes
    )
    gcp.seed_object(
        "amazonia-sim-runs", f"{rel_base}/outputs/Ma_Photo_Test__cn035.png", png_bytes, "image/png"
    )
    gcp.seed_object(
        "amazonia-sim-runs", f"{rel_base}/outputs/gallery.html", b"<html>ok</html>", "text/html"
    )
    orig_mount = f"{GCS_MOUNT_ROOT}/{rel_base}/outputs/originals/Ma_Photo_Test.png"
    out_mount = f"{GCS_MOUNT_ROOT}/{rel_base}/outputs/Ma_Photo_Test__cn035.png"
    summary_payload = {
        "meta": {"spec_name": spec_name, "mode": "controlnet_canny", "lora_scale": 1.2},
        "records": [
            {
                "source_filename": "Ma_Photo_Test.png",
                "original_copy_path": orig_mount,
                "canny_path": None,
                "width": 1024,
                "height": 768,
                "prompt": submitted["items"][0]["prompt"],
                "variants": [
                    {
                        "strength": 0.35,
                        "label": "Style libre (CN 0.35)",
                        "output_path": out_mount,
                    }
                ],
            }
        ],
    }
    gcp.seed_object(
        "amazonia-sim-runs",
        f"{rel_base}/outputs/apply_summary.json",
        json.dumps(summary_payload).encode(),
        "application/json",
    )
    batch_job["status"]["state"] = "SUCCEEDED"

    code, _, raw = _wsgi_call(app, "GET", f"/api/jobs/{spec_name}/{job_id}", headers=auth)
    assert code == 200
    detail = json.loads(raw)
    assert detail["state"] == "SUCCEEDED"
    assert detail["completed_count"] == 1
    variant = detail["records"][0]["variants"][0]
    assert variant["filename"] == "Ma_Photo_Test__cn035.png"

    # Full download URL + JPEG thumbnail endpoint
    dl_path = urllib.parse.urlsplit(variant["download_url"])
    code, hdrs, media_bytes = _wsgi_call(app, "GET", f"{dl_path.path}?{dl_path.query}")
    assert code == 200
    assert media_bytes == png_bytes
    assert "attachment" in hdrs.get("Content-Disposition", "")

    prev_path = urllib.parse.urlsplit(variant["preview_url"])
    code, th_hdrs, th_bytes = _wsgi_call(
        app, "GET", f"{prev_path.path}?{prev_path.query}&thumb=240"
    )
    assert code == 200
    assert th_hdrs["Content-Type"] == "image/jpeg"
    with Image.open(io.BytesIO(th_bytes)) as th_img:
        assert max(th_img.size) <= 240

    tampered_q = dl_path.query.replace("sig=", "sig=deadbeef")
    code, _, _ = _wsgi_call(app, "GET", f"{dl_path.path}?{tampered_q}")
    assert code == 403

    code, _, _ = _wsgi_call(
        app,
        "GET",
        f"/api/media?spec={spec_name}&job={job_id}&file=outputs/../../secret.txt&exp=9999999999&sig=abc",
    )
    assert code == 400


def test_persistent_gallery_hide_restore_and_reuse() -> None:
    app, gcp = _make_app()
    auth = {"Authorization": "Bearer super-secret-test-token"}
    png_bytes = _sample_png_bytes()

    # Seed two jobs (Niveau 1 and Niveau 2) on the SAME original filename
    jobs_seed = [
        ("amazonia_tribal", "lf-apply-amazonia-tribal-20261128-161247", 0.40, "cn040"),
        (
            "amazonia_tribal_graphic",
            "lf-apply-amazonia-tribal-graphic-20261128-174605",
            0.45,
            "cn045",
        ),
    ]
    for sp, jid, st, tag in jobs_seed:
        rel = f"lora-factory/{sp}/apply/{jid}"
        gcp.seed_object("amazonia-sim-runs", f"{rel}/outputs/originals/jaguar.jpg", png_bytes)
        gcp.seed_object("amazonia-sim-runs", f"{rel}/outputs/jaguar__{tag}.png", png_bytes)
        gcp.seed_object("amazonia-sim-runs", f"{rel}/outputs/edges/jaguar__canny.png", png_bytes)
        summary = {
            "meta": {"spec_name": sp, "mode": "controlnet_canny", "lora_scale": 1.2, "seed": 42},
            "records": [
                {
                    "source_filename": "jaguar.jpg",
                    "original_copy_path": f"{GCS_MOUNT_ROOT}/{rel}/outputs/originals/jaguar.jpg",
                    "canny_path": f"{GCS_MOUNT_ROOT}/{rel}/outputs/edges/jaguar__canny.png",
                    "width": 1280,
                    "height": 832,
                    "prompt": f"{sp}, jaguar",
                    "variants": [
                        {
                            "strength": st,
                            "label": f"CN {st:.2f}",
                            "output_path": f"{GCS_MOUNT_ROOT}/{rel}/outputs/jaguar__{tag}.png",
                        }
                    ],
                }
            ],
        }
        gcp.seed_object(
            "amazonia-sim-runs",
            f"{rel}/outputs/apply_summary.json",
            json.dumps(summary).encode(),
            "application/json",
        )

    # 1) Unified gallery groups both N1 and N2 variants under ONE original card
    code, _, raw = _wsgi_call(app, "GET", "/api/gallery", headers=auth)
    assert code == 200
    gal = json.loads(raw)
    assert gal["stats"]["originals_count"] == 1
    assert gal["stats"]["variants_count"] == 2
    orig = gal["originals"][0]
    assert orig["filename"] == "jaguar.jpg"
    assert [v["level"] for v in orig["variants"]] == [1, 2]
    assert orig["canny"] is not None
    # Download filenames across N1 and N2 are collision-free
    assert orig["variants"][0]["download_filename"] != orig["variants"][1]["download_filename"]

    # 2) Non-destructive hide & restore persisted in GCS
    v_id = orig["variants"][0]["id"]
    code, _, raw = _wsgi_call(
        app,
        "POST",
        "/api/gallery/visibility",
        body=json.dumps({"id": v_id, "hidden": True}).encode(),
        headers={**auth, "Content-Type": "application/json"},
    )
    assert code == 200
    assert json.loads(raw)["hidden_count"] == 1

    code, _, raw = _wsgi_call(app, "GET", "/api/gallery", headers=auth)
    gal2 = json.loads(raw)
    assert gal2["stats"]["hidden_variants_count"] == 1
    assert gal2["originals"][0]["variants"][0]["hidden"] is True
    assert gal2["originals"][0]["variants"][1]["hidden"] is False

    # Restore
    code, _, raw = _wsgi_call(
        app,
        "POST",
        "/api/gallery/visibility",
        body=json.dumps({"id": v_id, "hidden": False}).encode(),
        headers={**auth, "Content-Type": "application/json"},
    )
    assert code == 200
    assert json.loads(raw)["hidden_count"] == 0

    # 3) Reuse an existing original directly inside GCS for a brand-new job
    code, _, raw = _wsgi_call(
        app,
        "POST",
        "/api/jobs",
        body=json.dumps({"filter": "amazonia_tribal_graphic"}).encode(),
        headers={**auth, "Content-Type": "application/json"},
    )
    new_job = json.loads(raw)["job_id"]
    ref = orig["source_ref"]
    code, _, raw = _wsgi_call(
        app,
        "POST",
        f"/api/jobs/amazonia_tribal_graphic/{new_job}/reuse",
        body=json.dumps(
            {
                "source_spec": ref["spec_name"],
                "source_job_id": ref["job_id"],
                "source_rel_file": ref["rel_file"],
                "filename": ref["filename"],
            }
        ).encode(),
        headers={**auth, "Content-Type": "application/json"},
    )
    assert code == 201, raw.decode()
    assert json.loads(raw)["reused"] is True
    dst_key = (
        "amazonia-sim-runs",
        f"lora-factory/amazonia_tribal_graphic/apply/{new_job}/inputs/jaguar.jpg",
    )
    assert dst_key in gcp.objects


def test_sanitize_upload_filename() -> None:
    assert sanitize_upload_filename("../../Mon Chat (été).JPG") == "Mon_Chat_t.jpg"
    assert sanitize_upload_filename("photo.webp") == "photo.webp"
    assert sanitize_upload_filename("script.exe") == "script.png"


def test_quota_diagnosis_cancel_and_fallback_region_retry() -> None:
    app, gcp = _make_app()
    auth = {"Authorization": "Bearer super-secret-test-token"}
    png_bytes = _sample_png_bytes()

    # 1) Filters expose available L4 Spot regions and single-GPU quota metadata
    code, _, raw = _wsgi_call(app, "GET", "/api/filters", headers=auth)
    assert code == 200
    f_data = json.loads(raw)
    assert f_data["max_concurrent_gpus"] == 1
    assert [r["id"] for r in f_data["available_regions"]] == ["europe-west4", "europe-west1"]

    # 2) Submit Job 1 (Niveau 1) and mark it RUNNING in europe-west4
    code, _, raw = _wsgi_call(
        app,
        "POST",
        "/api/jobs",
        body=json.dumps({"filter": "amazonia_tribal"}).encode(),
        headers={**auth, "Content-Type": "application/json"},
    )
    job1 = json.loads(raw)["job_id"]
    _wsgi_call(
        app,
        "POST",
        f"/api/jobs/amazonia_tribal/{job1}/inputs?filename=iguane.png",
        body=png_bytes,
        headers={**auth, "Content-Type": "image/png"},
    )
    code, _, raw = _wsgi_call(
        app,
        "POST",
        f"/api/jobs/amazonia_tribal/{job1}/submit",
        body=json.dumps({"mode": "controlnet_canny", "strengths": [0.4]}).encode(),
        headers={**auth, "Content-Type": "application/json"},
    )
    assert code == 202
    sub1 = json.loads(raw)
    assert sub1["active_gpu_jobs_count"] == 0
    assert sub1["quota_warning"] is None
    gcp.jobs[job1]["status"]["state"] = "RUNNING"
    gcp.jobs[job1]["createTime"] = "2026-11-29T19:52:50Z"

    # 3) Submit Job 2 (Niveau 2) while Job 1 is RUNNING -> receives quota_warning
    code, _, raw = _wsgi_call(
        app,
        "POST",
        "/api/jobs",
        body=json.dumps({"filter": "amazonia_tribal_graphic"}).encode(),
        headers={**auth, "Content-Type": "application/json"},
    )
    job2 = json.loads(raw)["job_id"]
    _wsgi_call(
        app,
        "POST",
        f"/api/jobs/amazonia_tribal_graphic/{job2}/inputs?filename=tapir.png",
        body=png_bytes,
        headers={**auth, "Content-Type": "image/png"},
    )
    code, _, raw = _wsgi_call(
        app,
        "POST",
        f"/api/jobs/amazonia_tribal_graphic/{job2}/submit",
        body=json.dumps({"mode": "controlnet_canny", "strengths": [0.45]}).encode(),
        headers={**auth, "Content-Type": "application/json"},
    )
    assert code == 202
    sub2 = json.loads(raw)
    assert sub2["active_gpu_jobs_count"] == 1
    assert sub2["quota_warning"] is not None
    assert "GPU L4" in sub2["quota_warning"]

    # Simulate Cloud Batch OPERATIONAL_INFO stockout event on Job 2 while Job 1 is RUNNING
    gcp.jobs[job2]["createTime"] = "2026-11-29T19:56:15Z"
    gcp.jobs[job2]["status"]["state"] = "SCHEDULED"
    gcp.jobs[job2]["status"]["statusEvents"].append(
        {
            "eventTime": "2026-11-29T19:58:24Z",
            "type": "OPERATIONAL_INFO",
            "description": (
                "VM in Managed Instance Group meets error: Batch Error: "
                "code - CODE_GCE_ZONE_RESOURCE_POOL_EXHAUSTED"
            ),
        }
    )

    # Because Job 1 holds the single GPU quota, Job 2 diagnoses waiting_quota (NOT fallback switch)
    code, _, raw = _wsgi_call(app, "GET", f"/api/jobs/amazonia_tribal_graphic/{job2}", headers=auth)
    assert code == 200
    j2_detail = json.loads(raw)
    assert j2_detail["status_info"]["code"] == "waiting_quota"
    assert j2_detail["status_info"]["suggest_fallback_region"] is None
    assert "Amazonia Tribal" in j2_detail["status_info"]["summary"]
    assert j2_detail["status_info"]["can_cancel"] is True

    # 4) Once Job 1 succeeds, Job 2 diagnoses waiting_spot_capacity -> suggests europe-west1
    gcp.jobs[job1]["status"]["state"] = "SUCCEEDED"
    code, _, raw = _wsgi_call(app, "GET", f"/api/jobs/amazonia_tribal_graphic/{job2}", headers=auth)
    assert code == 200
    j2_stockout = json.loads(raw)
    assert j2_stockout["status_info"]["code"] == "waiting_spot_capacity"
    assert j2_stockout["status_info"]["suggest_fallback_region"] == "europe-west1"
    assert j2_stockout["status_info"]["can_retry"] is True

    # 5) Retry Job 2 on fallback region europe-west1 (cancel old + GCS copy + preserve prompts)
    code, _, raw = _wsgi_call(
        app,
        "POST",
        f"/api/jobs/amazonia_tribal_graphic/{job2}/retry",
        body=json.dumps({"region": "europe-west1", "cancel_original": True}).encode(),
        headers={**auth, "Content-Type": "application/json"},
    )
    assert code == 202, raw.decode()
    retried = json.loads(raw)
    job3 = retried["job_id"]
    assert job3 != job2
    assert retried["cancelled_previous"] is True
    assert retried["region"] == "europe-west1"
    assert gcp.jobs[job2]["status"]["state"] == "DELETION_IN_PROGRESS"

    # New job runs in europe-west1 while pulling worker image from europe-west4 Artifact Registry
    b3 = gcp.jobs[job3]
    assert "/locations/europe-west1/jobs/" in b3["name"]
    img_uri = b3["taskGroups"][0]["taskSpec"]["runnables"][0]["container"]["imageUri"]
    assert img_uri.startswith("europe-west4-docker.pkg.dev/")
    pol3 = b3["allocationPolicy"]["instances"][0]["policy"]
    assert pol3["provisioningModel"] == "SPOT"
    assert pol3["machineType"] == "g2-standard-8"
    assert (
        "amazonia-sim-runs",
        f"lora-factory/amazonia_tribal_graphic/apply/{job3}/inputs/tapir.png",
    ) in gcp.objects

    # Gallery discovers active job in europe-west1 too
    code, _, raw = _wsgi_call(app, "GET", "/api/gallery", headers=auth)
    assert code == 200
    gal = json.loads(raw)
    active_ids = [(a["job_id"], a["region"]) for a in gal["active_jobs"]]
    assert (job3, "europe-west1") in active_ids

    # 6) Explicit cancel on Job 3 transitions it to DELETION_IN_PROGRESS
    code, _, raw = _wsgi_call(
        app,
        "POST",
        f"/api/jobs/amazonia_tribal_graphic/{job3}/cancel",
        body=json.dumps({"region": "europe-west1"}).encode(),
        headers={**auth, "Content-Type": "application/json"},
    )
    assert code == 200
    cancelled = json.loads(raw)
    assert cancelled["cancelled"] is True
    assert cancelled["region"] == "europe-west1"
    assert gcp.jobs[job3]["status"]["state"] == "DELETION_IN_PROGRESS"


def test_multi_universe_watertight_galleries_and_cartoon_prompt_suffix(tmp_path: Path) -> None:
    # Copy real specs and add a temporary "dessins_animes" spec to verify full isolation
    specs_dir = tmp_path / "specs"
    specs_dir.mkdir()
    repo_specs = Path(__file__).resolve().parent.parent / "specs"
    for name in ("amazonia_tribal.yaml", "amazonia_tribal_graphic.yaml"):
        shutil.copy2(repo_specs / name, specs_dir / name)

    cartoon_spec = FilterSpec.model_validate(
        {
            "name": "dessins_animes",
            "mode": "style_filter",
            "trigger_word": "cartoon_da_v1",
            "description": "Filtre style dessin anime 2D",
            "raw_images_dir": "gs://amazonia-sim-runs/lora-factory/Dessins_Animes",
            "captioning": {"forbidden_terms": ["cartoon", "anime", "drawing"]},
            "training": {
                "targets": ["sdxl"],
                "gcp_region": "europe-west4",
                "gcs_bucket": "amazonia-sim-runs",
                "gcs_prefix": "lora-factory",
            },
        }
    )
    (specs_dir / "dessins_animes.yaml").write_text(
        yaml.safe_dump(cartoon_spec.model_dump(mode="json"), sort_keys=False),
        encoding="utf-8",
    )

    gcp = FakeGcpRestClient()
    gcp.seed_object(
        "amazonia-sim-runs",
        "lora-factory/amazonia_tribal_graphic/lf-train-amazonia-tribal-graphic-20261128-164339/"
        "output/amazonia_tribal_graphic_sdxl/amazonia_tribal_graphic_sdxl.safetensors",
        b"lora-amz",
    )
    gcp.seed_object(
        "amazonia-sim-runs",
        "lora-factory/dessins_animes/lf-train-dessins-animes-20261130-080000/"
        "output/dessins_animes_sdxl/dessins_animes_sdxl.safetensors",
        b"lora-cartoon",
    )

    png_bytes = _sample_png_bytes()
    # Seed the EXACT SAME original filename ("portrait.jpg") in BOTH universes
    for sp, jid, strengths in (
        (
            "amazonia_tribal_graphic",
            "lf-apply-amazonia-tribal-graphic-20261129-195435",
            [0.30, 0.40],
        ),
        ("dessins_animes", "lf-apply-dessins-animes-20261130-090000", [0.30, 0.40, 0.50, 0.62]),
    ):
        rel = f"lora-factory/{sp}/apply/{jid}"
        gcp.seed_object("amazonia-sim-runs", f"{rel}/outputs/originals/portrait.jpg", png_bytes)
        variants = []
        for st in strengths:
            tag = f"cn{int(round(st * 100)):03d}"
            gcp.seed_object("amazonia-sim-runs", f"{rel}/outputs/portrait__{tag}.png", png_bytes)
            variants.append(
                {
                    "strength": st,
                    "label": f"CN {st:.2f}",
                    "output_path": f"{GCS_MOUNT_ROOT}/{rel}/outputs/portrait__{tag}.png",
                }
            )
        summary = {
            "meta": {"spec_name": sp, "mode": "controlnet_canny", "lora_scale": 1.15, "seed": 77},
            "records": [
                {
                    "source_filename": "portrait.jpg",
                    "original_copy_path": f"{GCS_MOUNT_ROOT}/{rel}/outputs/originals/portrait.jpg",
                    "canny_path": None,
                    "width": 1024,
                    "height": 1024,
                    "prompt": f"{sp}, portrait",
                    "variants": variants,
                }
            ],
        }
        gcp.seed_object(
            "amazonia-sim-runs",
            f"{rel}/outputs/apply_summary.json",
            json.dumps(summary).encode(),
            "application/json",
        )

    def _fake_describer_factory(_spec: FilterSpec, _proj: str):
        def _desc(_im: Image.Image, _crop: CropRecord, _sp: FilterSpec) -> list[str]:
            return ["cartoon drawing", "smiling child", "sunny garden"]

        return _desc

    app = LoraStudioApp(
        specs_dir=specs_dir,
        gcp=gcp,
        access_token="super-secret-test-token",
        allowed_origins=("https://antoineacquaviva.github.io",),
        describer_factory=_fake_describer_factory,
    )
    auth = {"Authorization": "Bearer super-secret-test-token"}

    # 1) Both universes are now ready in /api/filters
    code, _, raw = _wsgi_call(app, "GET", "/api/filters", headers=auth)
    assert code == 200
    f_data = json.loads(raw)
    uni_map = {u["id"]: u for u in f_data["universes"]}
    assert uni_map["amazonia"]["ready"] is True
    assert uni_map["dessins_animes"]["ready"] is True
    assert uni_map["dessins_animes"]["filters"][0]["proposals_count"] == 4

    # 2) Galleries are strictly isolated even for the same original filename
    code, _, raw = _wsgi_call(app, "GET", "/api/gallery", headers=auth)
    assert code == 200
    gal = json.loads(raw)
    amz_gal = gal["universes"]["amazonia"]
    da_gal = gal["universes"]["dessins_animes"]
    assert amz_gal["stats"]["originals_count"] == 1
    assert amz_gal["stats"]["variants_count"] == 2
    assert da_gal["stats"]["originals_count"] == 1
    assert da_gal["stats"]["variants_count"] == 4
    assert amz_gal["originals"][0]["id"] == "original:amazonia:portrait.jpg"
    assert da_gal["originals"][0]["id"] == "original:dessins_animes:portrait.jpg"

    # Filtered endpoint ?universe= returns strictly that universe, and rejects unknown IDs
    code, _, raw = _wsgi_call(app, "GET", "/api/gallery?universe=dessins_animes", headers=auth)
    assert code == 200
    da_only = json.loads(raw)
    assert da_only["universe"] == "dessins_animes"
    assert len(da_only["originals"]) == 1
    assert da_only["originals"][0]["universe"] == "dessins_animes"

    code, _, _ = _wsgi_call(app, "GET", "/api/gallery?universe=inexistant", headers=auth)
    assert code == 400

    # 3) Legacy hidden ID ("original:portrait.jpg") hides ONLY Amazonia, never Dessins animés
    gcp.seed_object(
        "amazonia-sim-runs",
        "lora-factory/_studio/hidden.json",
        json.dumps({"hidden_ids": ["original:portrait.jpg"]}).encode(),
        "application/json",
    )
    code, _, raw = _wsgi_call(app, "GET", "/api/gallery", headers=auth)
    gal_legacy = json.loads(raw)
    assert gal_legacy["universes"]["amazonia"]["originals"][0]["hidden"] is True
    assert gal_legacy["universes"]["dessins_animes"]["originals"][0]["hidden"] is False

    # Restoring via namespaced Amazonia ID clears legacy entry too
    code, _, _ = _wsgi_call(
        app,
        "POST",
        "/api/gallery/visibility",
        body=json.dumps({"ids": ["original:amazonia:portrait.jpg"], "hidden": False}).encode(),
        headers={**auth, "Content-Type": "application/json"},
    )
    assert code == 200
    code, _, raw = _wsgi_call(app, "GET", "/api/gallery?universe=amazonia", headers=auth)
    assert json.loads(raw)["originals"][0]["hidden"] is False

    # 4) "Keep only 1" batch hide updates retained_count == 1 in Dessins animés only
    da_variants = da_gal["originals"][0]["variants"]
    ids_to_hide = [v["id"] for v in da_variants[1:]]
    code, _, _ = _wsgi_call(
        app,
        "POST",
        "/api/gallery/visibility",
        body=json.dumps({"ids": ids_to_hide, "hidden": True}).encode(),
        headers={**auth, "Content-Type": "application/json"},
    )
    assert code == 200
    code, _, raw = _wsgi_call(app, "GET", "/api/gallery?universe=dessins_animes", headers=auth)
    da_after = json.loads(raw)
    assert da_after["stats"]["retained_count"] == 1
    assert da_after["stats"]["visible_variants_count"] == 1
    assert da_after["stats"]["hidden_variants_count"] == 3

    # 5) Submitting a Dessins animés job uses cartoon prompt suffix (no "painted folk artwork")
    code, _, raw = _wsgi_call(
        app,
        "POST",
        "/api/jobs",
        body=json.dumps({"filter": "dessins_animes"}).encode(),
        headers={**auth, "Content-Type": "application/json"},
    )
    assert code == 201
    c_job = json.loads(raw)["job_id"]
    _wsgi_call(
        app,
        "POST",
        f"/api/jobs/dessins_animes/{c_job}/inputs?filename=kid.png",
        body=png_bytes,
        headers={**auth, "Content-Type": "image/png"},
    )
    code, _, raw = _wsgi_call(
        app,
        "POST",
        f"/api/jobs/dessins_animes/{c_job}/submit",
        body=json.dumps(
            {"mode": "controlnet_canny", "strengths": [0.30, 0.40, 0.50, 0.62]}
        ).encode(),
        headers={**auth, "Content-Type": "application/json"},
    )
    assert code == 202, raw.decode()
    submitted = json.loads(raw)
    assert submitted["universe"] == "dessins_animes"
    assert submitted["universe_title"] == "Dessins animés"
    prompt_out = submitted["items"][0]["prompt"]
    assert prompt_out.startswith("cartoon_da_v1, smiling child, sunny garden")
    assert "painted folk artwork" not in prompt_out
    assert "2d animated illustration" in prompt_out
