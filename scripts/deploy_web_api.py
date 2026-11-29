"""Remote Cloud Build + Cloud Run CPU deployment helper for the lora-factory web studio API."""

from __future__ import annotations

import argparse
import json
import secrets
import subprocess
import sys
from pathlib import Path

from lora_factory.vertex import resolve_gcp_project

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_REGION = "europe-west4"
DEFAULT_REPO = "lora-factory"
DEFAULT_SERVICE = "lora-factory-api"
DEFAULT_ORIGIN = "https://antoineacquaviva.github.io"


def _run(cmd: list[str], *, check: bool = True) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(cmd, cwd=REPO_ROOT, text=True, capture_output=True, check=False)
    if check and proc.returncode != 0:
        raise RuntimeError(
            f"Command failed ({proc.returncode}): {' '.join(cmd)}\n"
            f"{proc.stdout}\n{proc.stderr}".strip()
        )
    return proc


def _read_existing_access_token(service: str, region: str, project_id: str) -> str | None:
    proc = _run(
        [
            "gcloud",
            "--quiet",
            "run",
            "services",
            "describe",
            service,
            f"--project={project_id}",
            f"--region={region}",
            "--format=json(spec.template.spec.containers)",
        ],
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    try:
        data = json.loads(proc.stdout)
        containers = data.get("spec", {}).get("template", {}).get("spec", {}).get("containers", [])
        for container in containers:
            for env in container.get("env", []):
                if env.get("name") == "APP_ACCESS_TOKEN" and env.get("value"):
                    return str(env["value"]).strip()
    except (ValueError, KeyError, TypeError):
        return None
    return None


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build remotely via Cloud Build and deploy CPU Cloud Run API (scale-to-zero)."
    )
    parser.add_argument("--project", default=None, help="GCP project ID (defaults to ADC).")
    parser.add_argument("--region", default=DEFAULT_REGION, help="Cloud Run / AR region.")
    parser.add_argument("--repo", default=DEFAULT_REPO, help="Artifact Registry repository.")
    parser.add_argument("--service", default=DEFAULT_SERVICE, help="Cloud Run service name.")
    parser.add_argument(
        "--allowed-origins",
        default=DEFAULT_ORIGIN,
        help="Comma-separated allowed CORS origins (default GitHub Pages origin).",
    )
    parser.add_argument(
        "--token",
        default=None,
        help="Optional explicit APP_ACCESS_TOKEN (reuses existing Cloud Run token if omitted).",
    )
    parser.add_argument(
        "--rotate-token",
        action="store_true",
        help="Force generating a brand-new APP_ACCESS_TOKEN even if the service already exists.",
    )
    args = parser.parse_args()

    project_id = resolve_gcp_project(args.project)
    image_uri = f"{args.region}-docker.pkg.dev/{project_id}/{args.repo}/web-api:latest"
    reused_existing_token = False
    if args.token:
        access_token = args.token.strip()
    elif not args.rotate_token and (
        existing := _read_existing_access_token(args.service, args.region, project_id)
    ):
        access_token = existing
        reused_existing_token = True
    else:
        access_token = secrets.token_urlsafe(24)

    print(f"[1/2] Remote Cloud Build -> {image_uri} ...")
    _run(
        [
            "gcloud",
            "--quiet",
            "builds",
            "submit",
            ".",
            f"--project={project_id}",
            "--config=web_api/cloudbuild.yaml",
            "--ignore-file=web_api/.gcloudignore",
            f"--substitutions=_IMAGE_URI={image_uri}",
        ]
    )

    print(f"[2/2] Deploying Cloud Run CPU service '{args.service}' in {args.region} (min=0) ...")
    env_vars = (
        f"^@^GCP_PROJECT_ID={project_id}"
        f"@GCP_REGION={args.region}"
        f"@ALLOWED_ORIGINS={args.allowed_origins}"
        f"@APP_ACCESS_TOKEN={access_token}"
    )
    _run(
        [
            "gcloud",
            "--quiet",
            "run",
            "deploy",
            args.service,
            f"--project={project_id}",
            f"--region={args.region}",
            f"--image={image_uri}",
            "--platform=managed",
            "--cpu=1",
            "--memory=512Mi",
            "--min-instances=0",
            "--max-instances=3",
            "--timeout=180",
            "--allow-unauthenticated",
            f"--set-env-vars={env_vars}",
        ]
    )

    url_proc = _run(
        [
            "gcloud",
            "--quiet",
            "run",
            "services",
            "describe",
            args.service,
            f"--project={project_id}",
            f"--region={args.region}",
            "--format=value(status.url)",
        ]
    )
    service_url = url_proc.stdout.strip()

    iam_proc = _run(
        [
            "gcloud",
            "--quiet",
            "run",
            "services",
            "get-iam-policy",
            args.service,
            f"--project={project_id}",
            f"--region={args.region}",
        ],
        check=False,
    )
    public_invoker = "allUsers" in (iam_proc.stdout or "")

    print(f"\nCLOUD RUN READY: {service_url}")
    print(f"ALLOWED ORIGINS: {args.allowed_origins}")
    if not public_invoker:
        print(
            "\nNOTE (1-time Owner action required for browser access from GitHub Pages):\n"
            f"  gcloud run services add-iam-policy-binding {args.service} "
            f"--region={args.region} --project={project_id} "
            '--member="allUsers" --role="roles/run.invoker"'
        )
    if reused_existing_token:
        print("ACCESS TOKEN: preserved existing Cloud Run APP_ACCESS_TOKEN.")
    elif not args.token:
        print(f"GENERATED ACCESS TOKEN (save securely, never commit): {access_token}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
