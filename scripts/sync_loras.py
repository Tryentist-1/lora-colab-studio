#!/usr/bin/env python3
"""Sync LoRAs listed in registry/loras.json using Python standard library only.

Designed to run on bare RunPod Pods / Serverless containers with zero pip installs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

DEFAULT_REGISTRY_URL = (
    "https://raw.githubusercontent.com/Tryentist-1/lora-colab-studio/main/registry/loras.json"
)


def compute_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_registry(registry_source: str, hf_token: str | None = None) -> dict:
    if registry_source.startswith(("http://", "https://")):
        headers = {"User-Agent": "lora-colab-studio-sync/1.0"}
        req = urllib.request.Request(registry_source, headers=headers)
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read().decode("utf-8"))
    path = Path(registry_source).expanduser().resolve()
    return json.loads(path.read_text(encoding="utf-8"))


def download_file(url: str, dest: Path, hf_token: str | None = None) -> str:
    """Stream download to a .tmp file, return SHA-256 hex digest, and atomically rename."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".tmp")
    headers = {"User-Agent": "lora-colab-studio-sync/1.0"}
    if hf_token:
        headers["Authorization"] = f"Bearer {hf_token}"

    digest = hashlib.sha256()
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=120) as resp, tmp_path.open("wb") as out:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
                digest.update(chunk)
        os.replace(tmp_path, dest)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise
    return digest.hexdigest()


def sync_loras(
    *,
    target_dir: Path,
    registry_source: str,
    arch_filter: str | None = None,
    force: bool = False,
    hf_token: str | None = None,
) -> dict[str, int]:
    """Download missing or mismatched LoRAs from registry into <target_dir>/<arch>/<filename>."""
    data = load_registry(registry_source, hf_token=hf_token)
    entries = data.get("loras", [])
    target_dir = Path(target_dir).expanduser().resolve()

    stats = {"downloaded": 0, "skipped": 0, "filtered": 0}
    for entry in entries:
        arch = entry["arch"]
        if arch_filter and arch != arch_filter:
            stats["filtered"] += 1
            continue

        filename = entry["filename"]
        hf_url = entry.get("hf_url")
        expected_sha = (entry.get("sha256") or "").lower().strip()
        if not hf_url:
            print(f"[sync] Skipping {entry.get('name', filename)}: missing hf_url")
            stats["skipped"] += 1
            continue

        dest = target_dir / arch / filename
        if dest.exists() and not force:
            if not expected_sha or compute_sha256(dest).lower() == expected_sha:
                print(f"[sync] Up to date: {arch}/{filename}")
                stats["skipped"] += 1
                continue
            print(f"[sync] SHA-256 mismatch for {arch}/{filename}, re-downloading...")

        print(f"[sync] Downloading {hf_url} -> {dest}")
        actual_sha = download_file(hf_url, dest, hf_token=hf_token)
        if expected_sha and actual_sha.lower() != expected_sha:
            dest.unlink(missing_ok=True)
            raise ValueError(
                f"SHA-256 verification failed for {filename}: expected {expected_sha}, got {actual_sha}"
            )
        stats["downloaded"] += 1

    return stats


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    local_registry = Path(__file__).resolve().parent.parent / "registry" / "loras.json"
    default_registry = str(local_registry) if local_registry.exists() else DEFAULT_REGISTRY_URL

    parser = argparse.ArgumentParser(
        description="Sync published LoRAs from registry/loras.json into a ComfyUI loras directory (stdlib only)."
    )
    parser.add_argument(
        "--target-dir",
        type=Path,
        required=True,
        help="Destination loras directory (e.g., /workspace/ComfyUI/models/loras).",
    )
    parser.add_argument(
        "--registry",
        type=str,
        default=default_registry,
        help=f"Local path or HTTP URL to registry JSON (default: {default_registry}).",
    )
    parser.add_argument(
        "--arch",
        type=str,
        default=None,
        help="Optional architecture filter (e.g., z-image-turbo, flux-2-klein-9b).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download files even if already present with matching SHA-256.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    hf_token = os.environ.get("HF_TOKEN", "").strip() or None
    try:
        stats = sync_loras(
            target_dir=args.target_dir,
            registry_source=args.registry,
            arch_filter=args.arch,
            force=args.force,
            hf_token=hf_token,
        )
    except (urllib.error.URLError, ValueError, FileNotFoundError, KeyError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(
        f"[sync] Complete: downloaded={stats['downloaded']} "
        f"skipped={stats['skipped']} filtered={stats['filtered']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
