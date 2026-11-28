"""Offline unit tests for the Cloud Run pure-WSGI studio orchestrator (`web_api`)."""

from __future__ import annotations

import io
import json
import urllib.parse
from pathlib import Path
from typing import Any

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
        _ = region
        return self.jobs.get(job_id)

    def batch_list_jobs(self, region: str, *, page_size: int = 50) -> list[dict[str, Any]]:
        _ = (region, page_size)
        return list(self.jobs.values())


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
    # Seed both Niveau 1 (amazonia_tribal) and Niveau 2 (amazonia_tribal_graphic) LoRAs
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

    # Public health endpoint
    code, _, raw = _wsgi_call(app, "GET", "/api/health")
    assert code == 200
    assert json.loads(raw)["status"] == "ok"

    # Preflight CORS allowed vs blocked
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

    # Unauthorized requests rejected
    code, _, _ = _wsgi_call(app, "GET", "/api/filters")
    assert code == 401
    code, _, _ = _wsgi_call(
        app, "GET", "/api/filters", headers={"Authorization": "Bearer wrong-token"}
    )
    assert code == 401

    # Authorized filter discovery lists Niveau 1 then Niveau 2 with Final checkpoint first
    auth = {"Authorization": "Bearer super-secret-test-token"}
    code, _, raw = _wsgi_call(app, "GET", "/api/filters", headers=auth)
    assert code == 200
    data = json.loads(raw)
    names = [f["name"] for f in data["filters"]]
    assert names == ["amazonia_tribal", "amazonia_tribal_graphic"]
    assert data["filters"][0]["level_label"] == "Niveau 1"
    assert data["filters"][1]["level_label"] == "Niveau 2"
    assert data["filters"][0]["checkpoints"][0]["is_final"] is True
    assert len(data["filters"][0]["checkpoints"]) == 2


def test_end_to_end_upload_submit_poll_and_signed_media() -> None:
    app, gcp = _make_app()
    auth = {"Authorization": "Bearer super-secret-test-token"}

    # 1) Init job for Niveau 2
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

    # Reject corrupted non-image upload
    code, _, _ = _wsgi_call(
        app,
        "POST",
        f"/api/jobs/{spec_name}/{job_id}/inputs?filename=bad.png",
        body=b"not-a-real-image",
        headers=auth,
    )
    assert code == 400

    # 2) Upload valid PNG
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

    # 3) Submit Cloud Batch L4 Spot job with custom settings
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
    # Forbidden term "tribal painting" stripped by differential filter
    assert "tribal" not in submitted["items"][0]["prompt"]
    assert submitted["items"][0]["prompt"].startswith("amazonia_graphic_v1, green rectangle")

    # Verify FinOps guardrails in submitted Cloud Batch spec
    batch_job = gcp.jobs[job_id]
    policy = batch_job["allocationPolicy"]["instances"][0]["policy"]
    assert policy["machineType"] == "g2-standard-8"
    assert policy["provisioningModel"] == "SPOT"
    assert policy["accelerators"] == [{"type": "nvidia-l4", "count": 1}]
    assert batch_job["taskGroups"][0]["taskSpec"]["volumes"][0]["mountPath"] == GCS_MOUNT_ROOT

    # 4) Simulate GPU completion outputs in GCS and poll job
    rel_base = f"lora-factory/{spec_name}/apply/{job_id}"
    gcp.seed_object(
        "amazonia-sim-runs",
        f"{rel_base}/outputs/originals/Ma_Photo_Test.png",
        png_bytes,
        "image/png",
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
        "meta": {"spec_name": spec_name, "mode": "controlnet_canny"},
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

    # 5) Fetch signed media URL (download=1) and test tampered/path-traversal rejection
    dl_path = urllib.parse.urlsplit(variant["download_url"])
    code, hdrs, media_bytes = _wsgi_call(app, "GET", f"{dl_path.path}?{dl_path.query}")
    assert code == 200
    assert media_bytes == png_bytes
    assert "attachment" in hdrs.get("Content-Disposition", "")

    # Tampered signature rejected
    tampered_q = dl_path.query.replace("sig=", "sig=deadbeef")
    code, _, _ = _wsgi_call(app, "GET", f"{dl_path.path}?{tampered_q}")
    assert code == 403

    # Path traversal rejected
    code, _, _ = _wsgi_call(
        app,
        "GET",
        f"/api/media?spec={spec_name}&job={job_id}&file=outputs/../../secret.txt&exp=9999999999&sig=abc",
    )
    assert code == 400

    # History listing returns our job
    code, _, raw = _wsgi_call(app, "GET", "/api/jobs", headers=auth)
    assert code == 200
    listed = json.loads(raw)["jobs"]
    assert len(listed) == 1
    assert listed[0]["job_id"] == job_id


def test_sanitize_upload_filename() -> None:
    assert sanitize_upload_filename("../../Mon Chat (été).JPG") == "Mon_Chat_t.jpg"
    assert sanitize_upload_filename("photo.webp") == "photo.webp"
    assert sanitize_upload_filename("script.exe") == "script.png"
