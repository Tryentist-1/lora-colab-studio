#!/usr/bin/env python3
"""Prepare a local image/caption dataset into a flat zip for Google Colab ai-toolkit training."""

from __future__ import annotations

import argparse
import os
import re
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - optional when dotenv isn't installed
    load_dotenv = None

from PIL import Image, ImageOps

SUPPORTED_EXTS = {".jpg", ".jpeg", ".png"}
CONVERT_EXTS = {".webp", ".bmp", ".tif", ".tiff", ".jfif"}


def normalize_caption(
    text: str,
    trigger: str | None = None,
) -> str:
    """Strip whitespace and optionally prepend trigger word if missing."""
    cleaned = text.strip()
    if trigger:
        trig = trigger.strip()
        if trig and not re.search(rf"(?<!\w){re.escape(trig)}(?!\w)", cleaned, flags=re.IGNORECASE):
            cleaned = f"{trig}, {cleaned}" if cleaned else trig
    return cleaned


def prepare_dataset(
    source_dir: Path,
    out_dir: Path,
    name: str | None = None,
    trigger: str | None = None,
    create_missing_captions: bool = False,
    default_caption: str | None = None,
    min_size: int = 512,
    copy_to_drive: Path | None = None,
) -> dict:
    """Validate, convert unsupported images to PNG, normalize captions, and zip flat."""
    source_dir = Path(source_dir).expanduser().resolve()
    if not source_dir.exists() or not source_dir.is_dir():
        raise FileNotFoundError(f"Source directory does not exist: {source_dir}")

    dataset_name = (name or source_dir.name).strip()
    if not dataset_name:
        raise ValueError("Dataset name cannot be empty.")

    out_dir = Path(out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    zip_path = out_dir / f"{dataset_name}.zip"

    image_files = sorted(
        p
        for p in source_dir.iterdir()
        if p.is_file() and p.suffix.lower() in (SUPPORTED_EXTS | CONVERT_EXTS)
    )
    if not image_files:
        raise ValueError(
            f"No supported or convertible images found in {source_dir} "
            f"(supported: {sorted(SUPPORTED_EXTS | CONVERT_EXTS)})."
        )

    converted_count = 0
    captioned_count = 0
    missing_captions: list[str] = []
    small_images: list[tuple[str, int, int]] = []
    min_dim_seen: int | None = None
    max_dim_seen: int | None = None

    with tempfile.TemporaryDirectory(prefix="lora_prep_") as tmp_str:
        stage_dir = Path(tmp_str)

        for img_path in image_files:
            ext = img_path.suffix.lower()
            with Image.open(img_path) as raw_img:
                img = ImageOps.exif_transpose(raw_img)
                width, height = img.size
                shortest = min(width, height)
                longest = max(width, height)
                min_dim_seen = shortest if min_dim_seen is None else min(min_dim_seen, shortest)
                max_dim_seen = longest if max_dim_seen is None else max(max_dim_seen, longest)
                if shortest < min_size:
                    small_images.append((img_path.name, width, height))

                if ext in CONVERT_EXTS:
                    out_img_name = f"{img_path.stem}.png"
                    dest_img_path = stage_dir / out_img_name
                    if dest_img_path.exists():
                        raise ValueError(
                            f"Filename collision in dataset: multiple source files map to '{out_img_name}' "
                            f"(from '{img_path.name}')."
                        )
                    if img.mode in ("RGBA", "LA") or "transparency" in img.info:
                        canvas = Image.new("RGBA", img.size, (255, 255, 255, 255))
                        rgb_img = Image.alpha_composite(canvas, img.convert("RGBA")).convert("RGB")
                    else:
                        rgb_img = img.convert("RGB")
                    rgb_img.save(dest_img_path, format="PNG")
                    converted_count += 1
                else:
                    out_img_name = img_path.name
                    dest_img_path = stage_dir / out_img_name
                    if dest_img_path.exists():
                        raise ValueError(
                            f"Filename collision in dataset: multiple source files map to '{out_img_name}' "
                            f"(from '{img_path.name}')."
                        )
                    shutil.copy2(img_path, dest_img_path)

            txt_path = source_dir / f"{img_path.stem}.txt"
            out_txt_path = stage_dir / f"{img_path.stem}.txt"
            if txt_path.exists():
                raw_caption = txt_path.read_text(encoding="utf-8", errors="replace")
                final_caption = normalize_caption(raw_caption, trigger=trigger)
                out_txt_path.write_text(final_caption + "\n", encoding="utf-8")
                captioned_count += 1
            elif default_caption is not None:
                final_caption = normalize_caption(default_caption, trigger=trigger)
                out_txt_path.write_text(final_caption + "\n", encoding="utf-8")
                captioned_count += 1
            elif create_missing_captions:
                if not trigger or not trigger.strip():
                    raise ValueError("--create-missing-captions requires --trigger or --default-caption.")
                out_txt_path.write_text(trigger.strip() + "\n", encoding="utf-8")
                captioned_count += 1
            else:
                missing_captions.append(out_img_name)

        # Build a flat zip (no nested top-level folder).
        if zip_path.exists():
            zip_path.unlink()
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for item in sorted(stage_dir.iterdir()):
                if item.is_file():
                    zf.write(item, arcname=item.name)

    drive_dest: Path | None = None
    if copy_to_drive is not None:
        drive_root = Path(copy_to_drive).expanduser().resolve()
        drive_datasets_dir = drive_root / "datasets"
        drive_datasets_dir.mkdir(parents=True, exist_ok=True)
        drive_dest = drive_datasets_dir / zip_path.name
        shutil.copy2(zip_path, drive_dest)

    return {
        "name": dataset_name,
        "zip_path": str(zip_path),
        "drive_dest": str(drive_dest) if drive_dest else None,
        "total_images": len(image_files),
        "converted_count": converted_count,
        "captioned_count": captioned_count,
        "missing_captions": missing_captions,
        "small_images": small_images,
        "min_dim": min_dim_seen,
        "max_dim": max_dim_seen,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert/validate images & captions and package a flat zip for Google Colab training."
    )
    parser.add_argument("source_dir", type=Path, help="Local directory containing raw images and optional .txt captions.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("./prepared_datasets"),
        help="Output directory for <name>.zip (default: ./prepared_datasets).",
    )
    parser.add_argument("--name", type=str, default=None, help="Dataset name (default: basename of source_dir).")
    parser.add_argument(
        "--trigger",
        type=str,
        default=None,
        help="Trigger word to prepend to captions if not already present.",
    )
    parser.add_argument(
        "--create-missing-captions",
        action="store_true",
        help="Create missing .txt files using --trigger (or --default-caption).",
    )
    parser.add_argument(
        "--default-caption",
        type=str,
        default=None,
        help="Caption text to write for images without a matching .txt file.",
    )
    parser.add_argument(
        "--min-size",
        type=int,
        default=512,
        help="Warn if an image's shortest side is below this pixel count (default: 512).",
    )
    parser.add_argument(
        "--copy-to-drive",
        nargs="?",
        const="__ENV__",
        default=None,
        help="Copy <name>.zip to <drive>/datasets/<name>.zip (uses GDRIVE_STUDIO_DIR from .env when omitted).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    if load_dotenv is not None:
        load_dotenv()

    args = parse_args(argv)

    drive_target: Path | None = None
    if args.copy_to_drive == "__ENV__":
        env_drive = os.environ.get("GDRIVE_STUDIO_DIR", "").strip()
        if not env_drive:
            print("ERROR: --copy-to-drive passed with no path and GDRIVE_STUDIO_DIR is not set.", file=sys.stderr)
            return 1
        drive_target = Path(env_drive)
    elif args.copy_to_drive:
        drive_target = Path(args.copy_to_drive)

    try:
        summary = prepare_dataset(
            source_dir=args.source_dir,
            out_dir=args.out_dir,
            name=args.name,
            trigger=args.trigger,
            create_missing_captions=args.create_missing_captions,
            default_caption=args.default_caption,
            min_size=args.min_size,
            copy_to_drive=drive_target,
        )
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(f"=== Dataset Ready: {summary['name']} ===")
    print(f"Total images : {summary['total_images']}")
    print(f"Converted    : {summary['converted_count']} (-> .png)")
    print(f"Captioned    : {summary['captioned_count']} / {summary['total_images']}")
    print(f"Dimensions   : min side {summary['min_dim']} px, max side {summary['max_dim']} px")
    if summary["missing_captions"]:
        print(f"WARNING: {len(summary['missing_captions'])} image(s) missing .txt captions: {summary['missing_captions'][:10]}")
    if summary["small_images"]:
        print(f"WARNING: {len(summary['small_images'])} image(s) below {args.min_size} px min side:")
        for fname, w, h in summary["small_images"][:10]:
            print(f"  - {fname}: {w}x{h}")
    print(f"Zip archive  : {summary['zip_path']}")
    if summary["drive_dest"]:
        print(f"Copied to    : {summary['drive_dest']}")
    else:
        print(f"Next step    : Upload {summary['zip_path']} to MyDrive/lora-studio/datasets/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
