#!/usr/bin/env python3
"""Publish a winning LoRA checkpoint to Hugging Face, Runware, Local ComfyUI, and registry/loras.json."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - optional if dotenv isn't installed
    load_dotenv = None

try:
    import requests
except ImportError:  # pragma: no cover
    requests = None

try:
    from huggingface_hub import HfApi
except ImportError:  # pragma: no cover
    HfApi = None

SUPPORTED_RUNWARE_ARCHS = {
    "z-image",
    "z-image-turbo",
    "flux-2-klein-9b",
    "flux-2-klein-base-9b",
}

RUNWARE_API_URL = "https://api.runware.ai/v1"
AIR_PATTERN = re.compile(r"^[^:@\s]+:[^:@\s]+@[^:@\s]+$")
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}

BASE_MODEL_BY_ARCH = {
    "z-image": "Tongyi-MAI/Z-Image",
    "z-image-turbo": "Tongyi-MAI/Z-Image-Turbo",
    "flux-2-klein-9b": "black-forest-labs/FLUX.2-klein-9B",
    "flux-2-klein-base-9b": "black-forest-labs/FLUX.2-klein-base-9B",
}


def compute_sha256(path: Path) -> str:
    """Compute hex SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def slugify(text: str) -> str:
    """Convert display name into a URL/repo-safe lowercase slug."""
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", text.strip().lower()).strip("-")
    return slug or "lora"


def validate_air(air: str) -> str:
    """Validate Runware AIR identifier format: provider:model@version."""
    cleaned = air.strip()
    if not AIR_PATTERN.match(cleaned):
        raise ValueError(
            f"Invalid Runware AIR ID '{air}'. Expected format: provider:model@version (e.g., myorg:my-lora@1)."
        )
    return cleaned


def build_model_card(
    name: str,
    version: str,
    arch: str,
    filename: str,
    trigger_words: str | None = None,
    default_weight: float = 0.8,
    runware_air: str | None = None,
    sample_filenames: list[str] | None = None,
) -> str:
    """Generate a Hugging Face README.md model card with YAML frontmatter."""
    base_model = BASE_MODEL_BY_ARCH.get(arch, arch)
    tags = ["lora", "diffusion", arch, "comfyui", "runware", "ai-toolkit"]
    lines = [
        "---",
        f"base_model: {base_model}",
        "tags:",
        *[f"  - {tag}" for tag in tags],
        "---",
        "",
        f"# {name} ({version})",
        "",
        f"- **Architecture:** `{arch}`",
        f"- **Base Model:** `{base_model}`",
        f"- **Weights File:** `{filename}`",
        f"- **Recommended Weight:** `{default_weight}`",
    ]
    if trigger_words:
        lines.append(f"- **Trigger Words:** `{trigger_words}`")
    if runware_air:
        lines.append(f"- **Runware AIR:** `{runware_air}`")

    lines.extend(["", "## Usage Notes", ""])
    if arch.startswith("flux-2-klein"):
        lines.extend([
            "- **ComfyUI:** Load with `LoraLoaderModelOnly` (only the transformer is trained, not the Qwen3 text encoder).",
            "- **Steps / CFG:** ~20–50 steps at CFG `~4.0` on Base, or 4 steps at CFG `1.0` on distilled Klein 9B.",
        ])
    elif arch == "z-image-turbo":
        lines.extend([
            "- **ComfyUI:** Load directly onto `Z-Image-Turbo` (do **not** load the training adapter at inference).",
            "- **Steps / CFG:** ~8–9 steps at CFG `1.0`.",
        ])
    else:
        lines.extend([
            "- **ComfyUI:** Load directly onto `Z-Image` Base.",
            "- **Steps / CFG:** ~25–30 steps at CFG `3.5–4.0`.",
        ])

    if sample_filenames:
        lines.extend(["", "## Samples", ""])
        for sample_name in sample_filenames:
            lines.append(f"![{sample_name}](samples/{sample_name})")

    lines.append("")
    return "\n".join(lines)


def build_runware_payload(
    *,
    name: str,
    version: str,
    arch: str,
    download_url: str,
    unique_identifier: str,
    default_weight: float = 0.8,
    private: bool = False,
    air: str | None = None,
    trigger_words: str | None = None,
    task_uuid: str | None = None,
) -> dict[str, Any]:
    """Build a Runware modelUpload request task dictionary."""
    if arch not in SUPPORTED_RUNWARE_ARCHS:
        raise ValueError(f"Unsupported Runware architecture '{arch}'. Allowed: {sorted(SUPPORTED_RUNWARE_ARCHS)}")

    payload: dict[str, Any] = {
        "taskType": "modelUpload",
        "taskUUID": task_uuid or str(uuid.uuid4()),
        "category": "lora",
        "type": "positive",
        "architecture": arch,
        "format": "safetensors",
        "uniqueIdentifier": unique_identifier,
        "name": name,
        "version": version,
        "downloadURL": download_url,
        "private": private,
        "defaultWeight": default_weight,
    }
    if air:
        payload["air"] = validate_air(air)
    if trigger_words:
        payload["positiveTriggerWords"] = trigger_words
    return payload


def upload_to_huggingface(
    *,
    lora_path: Path,
    repo_id: str,
    name: str,
    version: str,
    arch: str,
    hf_token: str,
    trigger_words: str | None = None,
    default_weight: float = 0.8,
    sha256: str | None = None,
    samples_dir: Path | None = None,
    config_path: Path | None = None,
    runware_air: str | None = None,
    private: bool = False,
) -> str:
    """Create/reuse an HF model repo and upload weights, manifest, card, config, and up to 8 samples."""
    if HfApi is None:
        raise RuntimeError("huggingface_hub is required. Install dependencies from requirements-local.txt.")

    api = HfApi(token=hf_token)
    api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)

    filename = lora_path.name
    api.upload_file(
        path_or_fileobj=str(lora_path),
        path_in_repo=filename,
        repo_id=repo_id,
        repo_type="model",
    )

    sample_filenames: list[str] = []
    if samples_dir and samples_dir.exists() and samples_dir.is_dir():
        imgs = sorted(
            (p for p in samples_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )[:8]
        for img_path in imgs:
            sample_filenames.append(img_path.name)
            api.upload_file(
                path_or_fileobj=str(img_path),
                path_in_repo=f"samples/{img_path.name}",
                repo_id=repo_id,
                repo_type="model",
            )

    if config_path and config_path.exists():
        api.upload_file(
            path_or_fileobj=str(config_path),
            path_in_repo="run_config.yaml",
            repo_id=repo_id,
            repo_type="model",
        )

    manifest = {
        "name": name,
        "version": version,
        "architecture": arch,
        "base_model": BASE_MODEL_BY_ARCH.get(arch, arch),
        "filename": filename,
        "trigger_words": trigger_words,
        "default_weight": default_weight,
        "runware_air": runware_air,
        "sha256": sha256,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    readme_text = build_model_card(
        name=name,
        version=version,
        arch=arch,
        filename=filename,
        trigger_words=trigger_words,
        default_weight=default_weight,
        runware_air=runware_air,
        sample_filenames=sample_filenames,
    )

    with tempfile.TemporaryDirectory(prefix="lora_hf_") as tmp_str:
        tmp_dir = Path(tmp_str)
        manifest_path = tmp_dir / "manifest.json"
        readme_path = tmp_dir / "README.md"
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        readme_path.write_text(readme_text, encoding="utf-8")

        api.upload_file(
            path_or_fileobj=str(manifest_path),
            path_in_repo="manifest.json",
            repo_id=repo_id,
            repo_type="model",
        )
        api.upload_file(
            path_or_fileobj=str(readme_path),
            path_in_repo="README.md",
            repo_id=repo_id,
            repo_type="model",
        )

    return f"https://huggingface.co/{repo_id}/resolve/main/{filename}"


def _extract_runware_status(body: dict[str, Any]) -> dict[str, Any]:
    if body.get("errors"):
        raise RuntimeError(f"Runware API returned errors: {body['errors']}")
    data = body.get("data") or []
    if not data:
        raise RuntimeError(f"Runware API returned empty data: {body}")
    return data[-1]


def register_on_runware(
    *,
    payload: dict[str, Any],
    api_key: str,
    wait: bool = True,
    poll_interval: float = 5.0,
    timeout: float = 300.0,
    api_url: str = RUNWARE_API_URL,
) -> dict[str, Any]:
    """Submit a modelUpload task to Runware and optionally poll getResponse until ready."""
    if requests is None:
        raise RuntimeError("requests is required. Install dependencies from requirements-local.txt.")

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    resp = requests.post(api_url, headers=headers, json=[payload], timeout=60)
    resp.raise_for_status()
    entry = _extract_runware_status(resp.json())
    status = entry.get("status", "")
    print(f"[runware] status={status} message={entry.get('message', '')}")

    if status == "failed":
        raise RuntimeError(f"Runware modelUpload failed: {entry.get('message', entry)}")

    task_uuid = payload["taskUUID"]
    deadline = time.monotonic() + timeout
    while wait and status not in {"ready", "failed"}:
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Timed out waiting for Runware modelUpload {task_uuid} (last status={status}).")
        time.sleep(poll_interval)
        poll_resp = requests.post(
            api_url,
            headers=headers,
            json=[{"taskType": "getResponse", "taskUUID": task_uuid}],
            timeout=60,
        )
        poll_resp.raise_for_status()
        entry = _extract_runware_status(poll_resp.json())
        status = entry.get("status", "")
        print(f"[runware] status={status} message={entry.get('message', '')}")
        if status == "failed":
            raise RuntimeError(f"Runware modelUpload failed: {entry.get('message', entry)}")

    return entry


def copy_to_local_comfyui(lora_path: Path, comfy_dir: Path, arch: str) -> Path:
    """Copy the winning .safetensors into <comfy_dir>/<arch>/<filename>."""
    dest_dir = Path(comfy_dir).expanduser().resolve() / arch
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_path = dest_dir / lora_path.name
    shutil.copy2(lora_path, dest_path)
    return dest_path


def update_registry(registry_path: Path, entry: dict[str, Any]) -> None:
    """Upsert a LoRA entry into registry/loras.json."""
    registry_path = Path(registry_path)
    if registry_path.exists():
        data = json.loads(registry_path.read_text(encoding="utf-8"))
    else:
        data = {"loras": []}

    loras = data.setdefault("loras", [])
    match_idx: int | None = None
    for idx, existing in enumerate(loras):
        if entry.get("hf_repo") and existing.get("hf_repo") == entry["hf_repo"] and existing.get("filename") == entry["filename"]:
            match_idx = idx
            break
        if existing.get("name") == entry["name"] and existing.get("version") == entry["version"]:
            match_idx = idx
            break

    if match_idx is not None:
        loras[match_idx] = entry
    else:
        loras.append(entry)

    registry_path.parent.mkdir(parents=True, exist_ok=True)
    registry_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    default_registry = Path(__file__).resolve().parent.parent / "registry" / "loras.json"
    parser = argparse.ArgumentParser(
        description="Publish a winning LoRA checkpoint to Hugging Face, Runware, Local ComfyUI, and registry."
    )
    parser.add_argument("--lora", type=Path, required=True, help="Path to winning .safetensors file.")
    parser.add_argument("--arch", type=str, required=True, choices=sorted(SUPPORTED_RUNWARE_ARCHS))
    parser.add_argument("--name", type=str, required=True, help="Display name for the LoRA.")
    parser.add_argument("--repo", type=str, default=None, help="Hugging Face repo ID (owner/name).")
    parser.add_argument("--version", type=str, default="v1", help="Model version label (default: v1).")
    parser.add_argument("--trigger", type=str, default=None, help="Positive trigger words string.")
    parser.add_argument("--weight", type=float, default=0.8, help="Default LoRA weight (default: 0.8).")
    parser.add_argument("--air", type=str, default=None, help="Optional Runware AIR ID (provider:model@version).")
    parser.add_argument("--samples-dir", type=Path, default=None, help="Optional folder of sample images to upload.")
    parser.add_argument("--config", type=Path, default=None, help="Optional run_config.yaml to archive in HF repo.")
    parser.add_argument(
        "--comfy-dir",
        type=Path,
        default=None,
        help="Local ComfyUI models/loras dir (defaults to COMFYUI_LORAS_DIR env var).",
    )
    parser.add_argument("--registry", type=Path, default=default_registry, help="Path to registry/loras.json.")
    parser.add_argument(
        "--private-hf",
        action="store_true",
        help="Create/upload to a private Hugging Face repo (requires --skip-runware since Runware needs a public downloadURL).",
    )
    parser.add_argument("--private-runware", action="store_true", help="Mark uploaded model private on Runware.")
    parser.add_argument("--skip-hf", action="store_true", help="Skip Hugging Face upload.")
    parser.add_argument("--skip-runware", action="store_true", help="Skip Runware modelUpload registration.")
    parser.add_argument("--skip-local-copy", action="store_true", help="Skip copying to local ComfyUI folder.")
    parser.add_argument("--no-wait", action="store_true", help="Do not poll Runware until status='ready'.")
    parser.add_argument("--dry-run", action="store_true", help="Print planned actions and payload without network calls.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    if load_dotenv is not None:
        load_dotenv()

    args = parse_args(argv)
    lora_path = args.lora.expanduser().resolve()
    if not lora_path.exists() or lora_path.suffix.lower() != ".safetensors":
        print(f"ERROR: --lora must point to an existing .safetensors file: {lora_path}", file=sys.stderr)
        return 1

    slug = slugify(args.name)
    hf_username = os.environ.get("HF_USERNAME", "").strip()
    repo_id = args.repo or (f"{hf_username}/{slug}" if hf_username else None)

    air = args.air
    if not air:
        org_prefix = os.environ.get("RUNWARE_ORG_PREFIX", "").strip()
        if org_prefix:
            ver_num = args.version.lstrip("v") or args.version
            air = f"{org_prefix}:{slug}@{ver_num}"
    if air:
        try:
            air = validate_air(air)
        except ValueError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1

    sha256 = compute_sha256(lora_path)
    unique_id = sha256[:16]
    download_url = (
        f"https://huggingface.co/{repo_id}/resolve/main/{lora_path.name}"
        if repo_id
        else f"https://huggingface.co/<owner>/{slug}/resolve/main/{lora_path.name}"
    )

    comfy_dir = args.comfy_dir
    if comfy_dir is None:
        env_comfy = os.environ.get("COMFYUI_LORAS_DIR", "").strip()
        if env_comfy:
            comfy_dir = Path(env_comfy)

    if args.private_hf and not args.skip_runware:
        print(
            "ERROR: --private-hf requires --skip-runware because Runware modelUpload requires a public downloadURL. "
            "Pass --skip-runware or omit --private-hf.",
            file=sys.stderr,
        )
        return 1

    if args.dry_run:
        hf_visibility = "private" if args.private_hf else "public"
        print("=== DRY RUN ===")
        print(f"LoRA file  : {lora_path} (sha256={sha256})")
        print(f"HF repo    : {repo_id or '(unset — pass --repo or set HF_USERNAME)'} ({hf_visibility})")
        print(f"ComfyUI    : {comfy_dir / args.arch / lora_path.name if comfy_dir and not args.skip_local_copy else '(skipped)'}")
        print(f"Registry   : {args.registry}")
        if args.skip_runware:
            print("Runware payload: (skipped)")
        else:
            payload = build_runware_payload(
                name=args.name,
                version=args.version,
                arch=args.arch,
                download_url=download_url,
                unique_identifier=unique_id,
                default_weight=args.weight,
                private=args.private_runware,
                air=air,
                trigger_words=args.trigger,
            )
            print("Runware payload:")
            print(json.dumps(payload, indent=2))
        return 0

    hf_url: str | None = download_url if repo_id else None
    if not args.skip_hf:
        if not repo_id:
            print("ERROR: Specify --repo owner/name or set HF_USERNAME in .env.", file=sys.stderr)
            return 1
        hf_token = os.environ.get("HF_TOKEN", "").strip()
        if not hf_token:
            print("ERROR: HF_TOKEN is not set in environment or .env.", file=sys.stderr)
            return 1
        print(f"[hf] Uploading {lora_path.name} -> https://huggingface.co/{repo_id} ...")
        hf_url = upload_to_huggingface(
            lora_path=lora_path,
            repo_id=repo_id,
            name=args.name,
            version=args.version,
            arch=args.arch,
            hf_token=hf_token,
            trigger_words=args.trigger,
            default_weight=args.weight,
            sha256=sha256,
            samples_dir=args.samples_dir,
            config_path=args.config,
            runware_air=air,
            private=args.private_hf,
        )
        print(f"[hf] Uploaded: {hf_url}")

    runware_air: str | None = air
    if not args.skip_runware:
        api_key = os.environ.get("RUNWARE_API_KEY", "").strip()
        if not api_key:
            print("ERROR: RUNWARE_API_KEY is not set in environment or .env.", file=sys.stderr)
            return 1
        if not hf_url:
            print("ERROR: Cannot register on Runware without a Hugging Face download URL (specify --repo or remove --skip-hf).", file=sys.stderr)
            return 1
        payload = build_runware_payload(
            name=args.name,
            version=args.version,
            arch=args.arch,
            download_url=hf_url,
            unique_identifier=unique_id,
            default_weight=args.weight,
            private=args.private_runware,
            air=air,
            trigger_words=args.trigger,
        )
        print(f"[runware] Registering {args.name} ({args.arch}) from {hf_url} ...")
        result = register_on_runware(payload=payload, api_key=api_key, wait=not args.no_wait)
        runware_air = result.get("air") or runware_air
        print(f"[runware] Registered AIR: {runware_air}")

    if not args.skip_local_copy and comfy_dir is not None:
        copied = copy_to_local_comfyui(lora_path, comfy_dir, args.arch)
        print(f"[comfyui] Copied to {copied}")

    entry = {
        "name": args.name,
        "version": args.version,
        "arch": args.arch,
        "filename": lora_path.name,
        "hf_repo": repo_id,
        "hf_url": hf_url,
        "runware_air": runware_air,
        "trigger_words": args.trigger,
        "default_weight": args.weight,
        "sha256": sha256,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    update_registry(args.registry, entry)
    print(f"[registry] Updated {args.registry}")
    print("\nNext step for RunPod sync:")
    print(f"  git add {args.registry} && git commit -m \"Publish {args.name} {args.version}\" && git push")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
