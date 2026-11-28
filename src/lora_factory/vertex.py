"""Vertex AI ADC client factory and image preparation utilities."""

from __future__ import annotations

import io
import os
import subprocess

import google.auth
from google import genai
from google.genai import types
from PIL import Image, ImageOps


def resolve_gcp_project(explicit_project: str | None = None) -> str:
    """Resolve active GCP project via explicit arg, ADC, env, or gcloud config."""
    if explicit_project and explicit_project.strip():
        return explicit_project.strip()

    for env_key in ("GOOGLE_CLOUD_PROJECT", "GCLOUD_PROJECT", "CLOUDSDK_CORE_PROJECT"):
        val = os.environ.get(env_key, "").strip()
        if val:
            return val

    _, adc_project = google.auth.default()
    if adc_project:
        return str(adc_project)

    proc = subprocess.run(
        ["gcloud", "--quiet", "config", "get-value", "project"],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    if proc.returncode == 0 and proc.stdout.strip():
        return proc.stdout.strip()

    msg = "Unable to resolve GCP project ID from ADC, environment, or gcloud config."
    raise RuntimeError(msg)


def build_vertex_client(location: str, project_id: str | None = None) -> genai.Client:
    """Instantiate google-genai strictly in Vertex AI ADC mode (zero API keys)."""
    resolved_project = resolve_gcp_project(project_id)
    return genai.Client(vertexai=True, project=resolved_project, location=location)


def image_to_vertex_part(image: Image.Image, max_edge: int = 1536, quality: int = 90) -> types.Part:
    """Normalize and encode a Pillow image as JPEG bytes for Vertex AI Vision."""
    rgb = ImageOps.exif_transpose(image).convert("RGB")
    if max(rgb.size) > max_edge:
        rgb = rgb.copy()
        rgb.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)

    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=quality, optimize=True)
    return types.Part.from_bytes(data=buf.getvalue(), mime_type="image/jpeg")
