"""Lightweight ADC-authenticated REST client for GCS and Google Cloud Batch."""

from __future__ import annotations

import json
import urllib.parse
from typing import Any

import google.auth
from google.auth.transport.requests import AuthorizedSession

CLOUD_PLATFORM_SCOPES = ("https://www.googleapis.com/auth/cloud-platform",)
GCS_API_BASE = "https://storage.googleapis.com/storage/v1"
GCS_UPLOAD_BASE = "https://storage.googleapis.com/upload/storage/v1"
BATCH_API_BASE = "https://batch.googleapis.com/v1"


class GcpRestError(RuntimeError):
    """Raised when a Google Cloud REST API call returns a non-2xx status."""

    def __init__(self, message: str, status_code: int = 500) -> None:
        super().__init__(message)
        self.status_code = status_code


class GcpRestClient:
    """Thin GCS + Cloud Batch REST client backed by Application Default Credentials (ADC)."""

    def __init__(
        self,
        *,
        project_id: str | None = None,
        session: Any | None = None,
    ) -> None:
        if session is not None:
            self._session = session
            self.project_id = project_id or "amazonia-sim"
        else:
            creds, adc_project = google.auth.default(scopes=list(CLOUD_PLATFORM_SCOPES))
            self._session = AuthorizedSession(creds)
            self.project_id = project_id or str(adc_project or "amazonia-sim")

    # ------------------------------------------------------------------
    # Google Cloud Storage (JSON API)
    # ------------------------------------------------------------------

    def gcs_list_objects(self, bucket: str, prefix: str) -> list[dict[str, Any]]:
        """List all object metadata entries matching a prefix inside a bucket."""
        items: list[dict[str, Any]] = []
        page_token: str | None = None
        url = f"{GCS_API_BASE}/b/{urllib.parse.quote(bucket, safe='')}/o"

        while True:
            params: dict[str, str] = {"prefix": prefix, "maxResults": "1000"}
            if page_token:
                params["pageToken"] = page_token
            resp = self._session.get(url, params=params, timeout=30)
            if resp.status_code == 404:
                return []
            if resp.status_code >= 400:
                raise GcpRestError(
                    f"GCS list failed ({resp.status_code}): {resp.text[:300]}",
                    status_code=resp.status_code,
                )
            data = resp.json()
            items.extend(data.get("items", []))
            page_token = data.get("nextPageToken")
            if not page_token:
                break
        return items

    def gcs_upload_bytes(
        self,
        bucket: str,
        object_name: str,
        data: bytes,
        *,
        content_type: str = "application/octet-stream",
    ) -> dict[str, Any]:
        """Upload raw bytes to gs://<bucket>/<object_name>."""
        url = f"{GCS_UPLOAD_BASE}/b/{urllib.parse.quote(bucket, safe='')}/o"
        params = {"uploadType": "media", "name": object_name}
        resp = self._session.post(
            url,
            params=params,
            data=data,
            headers={"Content-Type": content_type},
            timeout=60,
        )
        if resp.status_code >= 400:
            raise GcpRestError(
                f"GCS upload failed for {object_name} ({resp.status_code}): {resp.text[:300]}",
                status_code=resp.status_code,
            )
        return dict(resp.json())

    def gcs_copy_object(
        self,
        src_bucket: str,
        src_object: str,
        dst_bucket: str,
        dst_object: str,
    ) -> dict[str, Any]:
        """Server-side copy of a GCS object without downloading bytes through Cloud Run."""
        sb = urllib.parse.quote(src_bucket, safe="")
        so = urllib.parse.quote(src_object, safe="")
        db = urllib.parse.quote(dst_bucket, safe="")
        do = urllib.parse.quote(dst_object, safe="")
        url = f"{GCS_API_BASE}/b/{sb}/o/{so}/copyTo/b/{db}/o/{do}"
        resp = self._session.post(url, json={}, timeout=60)
        if resp.status_code >= 400:
            raise GcpRestError(
                f"GCS copy failed ({src_object} -> {dst_object}, {resp.status_code}): "
                f"{resp.text[:300]}",
                status_code=resp.status_code,
            )
        return dict(resp.json())

    def gcs_download_bytes(self, bucket: str, object_name: str) -> tuple[bytes, str] | None:
        """Download object bytes and content-type from GCS; returns None if 404."""
        encoded_name = urllib.parse.quote(object_name, safe="")
        url = f"{GCS_API_BASE}/b/{urllib.parse.quote(bucket, safe='')}/o/{encoded_name}"
        resp = self._session.get(url, params={"alt": "media"}, timeout=60)
        if resp.status_code == 404:
            return None
        if resp.status_code >= 400:
            raise GcpRestError(
                f"GCS download failed for {object_name} ({resp.status_code}): {resp.text[:300]}",
                status_code=resp.status_code,
            )
        ctype = resp.headers.get("Content-Type", "application/octet-stream")
        return resp.content, ctype

    def gcs_download_json(self, bucket: str, object_name: str) -> dict[str, Any] | None:
        """Download and parse a JSON object from GCS; returns None if missing."""
        result = self.gcs_download_bytes(bucket, object_name)
        if result is None:
            return None
        raw_bytes, _ = result
        parsed = json.loads(raw_bytes.decode("utf-8"))
        return parsed if isinstance(parsed, dict) else None

    # ------------------------------------------------------------------
    # Google Cloud Batch (REST v1)
    # ------------------------------------------------------------------

    def batch_submit_job(
        self,
        region: str,
        job_id: str,
        job_spec: dict[str, Any],
    ) -> dict[str, Any]:
        """Submit a Cloud Batch job spec JSON."""
        url = f"{BATCH_API_BASE}/projects/{self.project_id}/locations/{region}/jobs"
        resp = self._session.post(
            url,
            params={"jobId": job_id},
            json=job_spec,
            timeout=60,
        )
        if resp.status_code >= 400:
            raise GcpRestError(
                f"Cloud Batch submit failed ({resp.status_code}): {resp.text[:400]}",
                status_code=resp.status_code,
            )
        return dict(resp.json())

    def batch_get_job(self, region: str, job_id: str) -> dict[str, Any] | None:
        """Fetch a single Cloud Batch job resource; returns None if 404."""
        url = (
            f"{BATCH_API_BASE}/projects/{self.project_id}/locations/{region}/jobs/"
            f"{urllib.parse.quote(job_id, safe='')}"
        )
        resp = self._session.get(url, timeout=30)
        if resp.status_code == 404:
            return None
        if resp.status_code >= 400:
            raise GcpRestError(
                f"Cloud Batch get failed ({resp.status_code}): {resp.text[:300]}",
                status_code=resp.status_code,
            )
        return dict(resp.json())

    def batch_list_jobs(self, region: str, *, page_size: int = 50) -> list[dict[str, Any]]:
        """List recent Cloud Batch jobs in the configured project and region."""
        url = f"{BATCH_API_BASE}/projects/{self.project_id}/locations/{region}/jobs"
        resp = self._session.get(url, params={"pageSize": str(page_size)}, timeout=30)
        if resp.status_code >= 400:
            raise GcpRestError(
                f"Cloud Batch list failed ({resp.status_code}): {resp.text[:300]}",
                status_code=resp.status_code,
            )
        data = resp.json()
        jobs = list(data.get("jobs", []))
        jobs.sort(key=lambda j: str(j.get("createTime", "")), reverse=True)
        return jobs

    def batch_delete_job(self, region: str, job_id: str) -> dict[str, Any]:
        """Cancel/delete a Cloud Batch job; returns {} if already absent (404)."""
        url = (
            f"{BATCH_API_BASE}/projects/{self.project_id}/locations/{region}/jobs/"
            f"{urllib.parse.quote(job_id, safe='')}"
        )
        resp = self._session.delete(url, timeout=30)
        if resp.status_code == 404:
            return {}
        if resp.status_code >= 400:
            raise GcpRestError(
                f"Cloud Batch delete failed ({resp.status_code}): {resp.text[:300]}",
                status_code=resp.status_code,
            )
        return dict(resp.json()) if resp.text.strip() else {}
