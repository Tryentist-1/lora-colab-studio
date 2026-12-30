#!/usr/bin/env python3
"""Headless Google Colab CLI runner for ostris/ai-toolkit LoRA training.

Drives the official `colab` CLI (`google-colab-cli`) to:
  1. Allocate a GPU VM (`colab new`).
  2. Guard against under-provisioned GPUs (VRAM check).
  3. Upload dataset zip, generated run_config.yaml, and optional HF token (via 0600 file).
  4. Install ostris/ai-toolkit via uv and verify CUDA in a fresh subprocess.
  5. Run training with heartbeat lines and a finite wall-clock timeout.
  6. Retrieve samples, logs, and .safetensors checkpoints (plus optional Drive copy).
  7. Always stop the Colab VM in a `finally:` block so zero idle CUs are burned.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path
from typing import Any

import yaml

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - optional when dotenv isn't installed
    load_dotenv = None

REPO_ROOT = Path(__file__).resolve().parent.parent
GATED_MODEL_PREFIXES = ("black-forest-labs/",)
ARTIFACTS_PREFIX = "ARTIFACTS_JSON:"


def find_colab_bin() -> str:
    """Locate the `colab` CLI binary."""
    found = shutil.which("colab")
    if found:
        return found
    fallback = Path.home() / ".local" / "bin" / "colab"
    if fallback.exists() and os.access(fallback, os.X_OK):
        return str(fallback)
    raise FileNotFoundError(
        "Could not find 'colab' CLI. Install it with: uv tool install google-colab-cli"
    )


def sanitize_session_name(run_name: str) -> str:
    """Return a Colab-safe session name (lowercase alnum/hyphens, max 32 chars)."""
    cleaned = re.sub(r"[^a-zA-Z0-9-]+", "-", run_name.strip().lower()).strip("-")
    return (cleaned or "lora-run")[:32].rstrip("-") or "lora-run"


def is_gated_model(cfg: dict[str, Any]) -> bool:
    """Return True if the preset targets a known gated Hugging Face model."""
    proc = cfg.get("config", {}).get("process", [{}])[0]
    model_id = str(proc.get("model", {}).get("name_or_path", "")).strip()
    return model_id.startswith(GATED_MODEL_PREFIXES)


def build_run_config(
    *,
    preset_path: Path,
    dataset_name: str,
    run_name: str,
    trigger: str | None = None,
    steps: int = 0,
    lr: float = 0.0,
    rank: int = 0,
    save_every: int = 0,
    sample_every: int = 0,
    prompts: str = "",
) -> dict[str, Any]:
    """Load a preset YAML and apply explicit non-zero/non-empty overrides."""
    if not preset_path.exists():
        raise FileNotFoundError(f"Preset config not found: {preset_path}")

    with preset_path.open("r", encoding="utf-8") as f:
        cfg: dict[str, Any] = yaml.safe_load(f)

    cfg["config"]["name"] = run_name
    proc = cfg["config"]["process"][0]
    proc["training_folder"] = "/content/output"
    proc["datasets"][0]["folder_path"] = f"/content/dataset/{dataset_name}"

    if trigger and trigger.strip():
        proc["trigger_word"] = trigger.strip()
    if int(rank) > 0:
        proc["network"]["linear"] = int(rank)
        proc["network"]["linear_alpha"] = int(rank)
    if int(steps) > 0:
        proc["train"]["steps"] = int(steps)
    if float(lr) > 0:
        proc["train"]["lr"] = float(lr)
    if int(save_every) > 0:
        proc["save"]["save_every"] = int(save_every)
    if int(sample_every) > 0:
        proc["sample"]["sample_every"] = int(sample_every)

    if prompts and prompts.strip():
        parsed_prompts = [p.strip() for p in prompts.split("|") if p.strip()]
        if parsed_prompts:
            proc["sample"]["prompts"] = parsed_prompts

    return cfg


def _gpu_check_script(min_vram_gb: int) -> str:
    return f"""import subprocess, torch
subprocess.run(["nvidia-smi"], check=False)
if not torch.cuda.is_available():
    raise RuntimeError("No CUDA GPU detected on Colab VM.")
props = torch.cuda.get_device_properties(0)
vram_gb = props.total_memory / (1024 ** 3)
print(f"Detected GPU: {{props.name}} ({{vram_gb:.1f}} GB VRAM)", flush=True)
if vram_gb < {int(min_vram_gb)}:
    raise RuntimeError(
        f"GPU VRAM ({{vram_gb:.1f}} GB) is below min_vram_gb={int(min_vram_gb)}."
    )
"""


def _setup_script(dataset_name: str) -> str:
    return f"""import importlib.util, os, shutil, subprocess, sys, zipfile
from pathlib import Path

tok_path = Path("/content/.hf_token")
if tok_path.exists():
    tok = tok_path.read_text(encoding="utf-8").strip()
    tok_path.unlink(missing_ok=True)
    if tok:
        os.environ["HF_TOKEN"] = tok
        from huggingface_hub import login
        login(token=tok, add_to_git_credential=False)
        print("Authenticated with Hugging Face.", flush=True)

dataset_name = {dataset_name!r}
local_dataset = Path("/content/dataset") / dataset_name
if local_dataset.exists():
    shutil.rmtree(local_dataset)
local_dataset.mkdir(parents=True, exist_ok=True)
Path("/content/output").mkdir(parents=True, exist_ok=True)

zip_path = Path("/content/dataset.zip")
print(f"Extracting {{zip_path}} -> {{local_dataset}} ...", flush=True)
with zipfile.ZipFile(zip_path, "r") as zf:
    zf.extractall(local_dataset)

# Remove macOS zip junk if present.
macosx_dir = local_dataset / "__MACOSX"
if macosx_dir.exists():
    shutil.rmtree(macosx_dir)

# Flatten single nested wrapper directory if present (e.g. my_pack/...).
entries = list(local_dataset.iterdir())
if len(entries) == 1 and entries[0].is_dir():
    nested = entries[0]
    print(f"Flattening nested folder: {{nested.name}}/", flush=True)
    for item in list(nested.iterdir()):
        shutil.move(str(item), str(local_dataset / item.name))
    shutil.rmtree(nested)

# Flatten an images/ subfolder when images aren't at root (e.g. PACK.md + images/).
supported = {{".jpg", ".jpeg", ".png"}}
has_root_images = any(p.is_file() and p.suffix.lower() in supported for p in local_dataset.iterdir())
images_subdir = local_dataset / "images"
if not has_root_images and images_subdir.exists() and images_subdir.is_dir():
    print("Flattening 'images/' subfolder inside dataset...", flush=True)
    for item in list(images_subdir.iterdir()):
        shutil.move(str(item), str(local_dataset / item.name))
    shutil.rmtree(images_subdir)

imgs = [p for p in local_dataset.iterdir() if p.is_file() and p.suffix.lower() in supported]
txts = [p for p in local_dataset.iterdir() if p.is_file() and p.suffix.lower() == ".txt"]
print(f"Staged {{len(imgs)}} image(s) and {{len(txts)}} caption file(s).", flush=True)
if not imgs:
    raise RuntimeError(f"No supported images found in {{local_dataset}}!")

if shutil.which("uv") is None:
    print("Installing uv...", flush=True)
    subprocess.run(["pip", "install", "-q", "uv"], check=True)

ai_toolkit_dir = Path("/content/ai-toolkit")
if not ai_toolkit_dir.exists():
    print("Cloning ostris/ai-toolkit...", flush=True)
    subprocess.run(
        ["git", "clone", "--depth", "50", "https://github.com/ostris/ai-toolkit.git", str(ai_toolkit_dir)],
        check=True,
    )
else:
    print("Reusing existing /content/ai-toolkit checkout.", flush=True)

print("Installing ai-toolkit requirements with uv...", flush=True)
base_reqs = ai_toolkit_dir / "requirements_base.txt"
if sys.version_info >= (3, 13) and base_reqs.exists():
    print("Python 3.13+ detected -> installing requirements_base.txt with scipy>=1.14.1 (skipping cp312-only scipy==1.12.0 pin)...", flush=True)
    uv_cmd = ["uv", "pip", "install", "--system", "-r", str(base_reqs), "scipy>=1.14.1"]
else:
    uv_cmd = ["uv", "pip", "install", "--system", "-r", str(ai_toolkit_dir / "requirements.txt")]
subprocess.run(uv_cmd, check=True)

if importlib.util.find_spec("hf_transfer") is not None:
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
    print("hf_transfer available and enabled.", flush=True)

subprocess.run(
    [
        "python",
        "-c",
        "import torch; assert torch.cuda.is_available(), 'CUDA became unavailable after install!'; "
        "print(f'Setup complete. PyTorch: {{torch.__version__}}, GPU: {{torch.cuda.get_device_name(0)}}')",
    ],
    check=True,
)
"""


def _train_script(max_minutes: int) -> str:
    max_seconds = max(60, int(max_minutes) * 60)
    return f"""import os, queue, subprocess, threading, time
from pathlib import Path

max_seconds = {max_seconds}
log_path = Path("/content/train.log")
env = {{**os.environ, "PYTHONUNBUFFERED": "1"}}

print(f"Launching ostris/ai-toolkit (max_minutes={{max_seconds // 60}})...", flush=True)
start = time.monotonic()
q: queue.Queue[str | None] = queue.Queue()

proc = subprocess.Popen(
    ["python", "/content/ai-toolkit/run.py", "/content/run_config.yaml"],
    cwd="/content/ai-toolkit",
    env=env,
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
    bufsize=1,
)

def _reader() -> None:
    assert proc.stdout is not None
    with log_path.open("w", encoding="utf-8") as lf:
        for line in proc.stdout:
            lf.write(line)
            lf.flush()
            q.put(line)
    q.put(None)

t = threading.Thread(target=_reader, daemon=True)
t.start()

timed_out = False
try:
    while True:
        elapsed = time.monotonic() - start
        if elapsed > max_seconds:
            timed_out = True
            print(f"\\n[timeout] Exceeded {{max_seconds // 60}}m wall-clock limit; terminating training...", flush=True)
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=10)
            break
        try:
            item = q.get(timeout=60)
        except queue.Empty:
            print(f"[heartbeat] training still running (elapsed {{(time.monotonic() - start) / 60:.1f}}m)...", flush=True)
            continue
        if item is None:
            break
        print(item, end="", flush=True)
finally:
    t.join(timeout=15)

rc = proc.wait()
if timed_out:
    raise RuntimeError(f"Training terminated after exceeding max_minutes={{max_seconds // 60}} (exit={{rc}}).")
if rc != 0:
    raise RuntimeError(f"Training exited with non-zero status {{rc}}.")
print(f"\\nTraining finished cleanly in {{(time.monotonic() - start) / 60:.1f}}m.", flush=True)
"""


def _pack_artifacts_script(run_name: str) -> str:
    return f"""import json, tarfile
from pathlib import Path

run_dir = Path("/content/output") / {run_name!r}
tar_path = Path("/content/samples_and_logs.tar")
with tarfile.open(tar_path, "w") as tf:
    samples_dir = run_dir / "samples"
    if samples_dir.exists():
        for p in sorted(samples_dir.rglob("*")):
            if p.is_file():
                tf.add(p, arcname=str(p.relative_to(run_dir)))
    for extra in (Path("/content/run_config.yaml"), Path("/content/train.log")):
        if extra.exists():
            tf.add(extra, arcname=extra.name)

checkpoints = []
if run_dir.exists():
    for ckpt in sorted(run_dir.rglob("*.safetensors")):
        checkpoints.append({{
            "remote": str(ckpt),
            "rel": str(ckpt.relative_to(run_dir)),
            "bytes": ckpt.stat().st_size,
        }})

print({ARTIFACTS_PREFIX!r} + json.dumps({{"tar": str(tar_path), "checkpoints": checkpoints}}), flush=True)
"""


def _run_cmd(cmd: list[str], *, check: bool = True, capture: bool = False) -> subprocess.CompletedProcess[str]:
    if capture:
        return subprocess.run(cmd, check=check, text=True, capture_output=True)
    return subprocess.run(cmd, check=check, text=True)


def _exec_script(colab_bin: str, session: str, code: str, *, timeout: int, capture: bool = False) -> subprocess.CompletedProcess[str]:
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(code)
        tmp_path = Path(tf.name)
    try:
        return _run_cmd(
            [colab_bin, "exec", "-s", session, "--timeout", str(timeout), "-f", str(tmp_path)],
            check=True,
            capture=capture,
        )
    finally:
        tmp_path.unlink(missing_ok=True)


def _safe_extract_tar(tar_path: Path, dest_dir: Path) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_resolved = dest_dir.resolve()
    with tarfile.open(tar_path, "r") as tf:
        for member in tf.getmembers():
            target = (dest_resolved / member.name).resolve()
            if dest_resolved not in target.parents and target != dest_resolved:
                raise ValueError(f"Refusing unsafe tar member path: {member.name}")
        tf.extractall(dest_resolved)


def _resolve_drive_dir(arg_value: str | None) -> Path | None:
    if arg_value is None:
        return None
    if arg_value == "__ENV__":
        env_drive = os.environ.get("GDRIVE_STUDIO_DIR", "").strip()
        if not env_drive:
            print("WARNING: --copy-to-drive requested but GDRIVE_STUDIO_DIR is not set; skipping Drive copy.", flush=True)
            return None
        return Path(env_drive).expanduser().resolve()
    return Path(arg_value).expanduser().resolve()


def _retrieve_artifacts(
    *,
    colab_bin: str,
    session: str,
    run_name: str,
    local_run_dir: Path,
    drive_dir: Path | None,
) -> None:
    print(f"\n[artifacts] Packing samples, logs, and listing checkpoints for {run_name}...", flush=True)
    res = _exec_script(colab_bin, session, _pack_artifacts_script(run_name), timeout=300, capture=True)
    if res.stdout:
        print(res.stdout, end="", flush=True)
    if res.stderr:
        print(res.stderr, end="", file=sys.stderr, flush=True)

    manifest: dict[str, Any] | None = None
    for line in (res.stdout or "").splitlines():
        if line.startswith(ARTIFACTS_PREFIX):
            manifest = json.loads(line[len(ARTIFACTS_PREFIX):].strip())
    if not manifest:
        print("[artifacts] WARNING: Could not parse ARTIFACTS_JSON from remote output.", flush=True)
        return

    local_run_dir.mkdir(parents=True, exist_ok=True)
    local_tar = local_run_dir / "_samples_and_logs.tar"
    try:
        _run_cmd([colab_bin, "download", "-s", session, manifest["tar"], str(local_tar)], check=True)
        _safe_extract_tar(local_tar, local_run_dir)
        print(f"[artifacts] Extracted samples and logs -> {local_run_dir}", flush=True)
    finally:
        local_tar.unlink(missing_ok=True)

    checkpoints = manifest.get("checkpoints") or []
    print(f"[artifacts] Downloading {len(checkpoints)} checkpoint(s)...", flush=True)
    for ckpt in checkpoints:
        remote_path = ckpt["remote"]
        rel_path = Path(ckpt["rel"])
        local_ckpt = local_run_dir / rel_path
        local_ckpt.parent.mkdir(parents=True, exist_ok=True)
        size_mb = ckpt.get("bytes", 0) / (1024 * 1024)
        print(f"  - {rel_path} ({size_mb:.1f} MB)...", flush=True)
        _run_cmd([colab_bin, "download", "-s", session, remote_path, str(local_ckpt)], check=True)

    if drive_dir is not None:
        drive_dest = drive_dir / "output" / run_name
        drive_dest.parent.mkdir(parents=True, exist_ok=True)
        print(f"[artifacts] Copying run output -> {drive_dest} ...", flush=True)
        shutil.copytree(local_run_dir, drive_dest, dirs_exist_ok=True)
        print(f"[artifacts] Drive copy complete: {drive_dest}", flush=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run ostris/ai-toolkit LoRA training headlessly on Google Colab via `colab` CLI."
    )
    parser.add_argument("--dataset", type=Path, required=True, help="Local flat dataset .zip file.")
    parser.add_argument("--preset", type=str, required=True, help="Preset name in configs/ (without .yaml).")
    parser.add_argument("--run-name", type=str, required=True, help="Output run name.")
    parser.add_argument("--trigger", type=str, default=None, help="Trigger word override.")
    parser.add_argument("--gpu", type=str, default="L4", help="Colab GPU variant (default: L4).")
    parser.add_argument("--min-vram-gb", type=int, default=20, help="Minimum required VRAM in GB (default: 20).")
    parser.add_argument("--steps", type=int, default=0, help="Override steps (0 = preset default).")
    parser.add_argument("--lr", type=float, default=0.0, help="Override learning rate (0.0 = preset default).")
    parser.add_argument("--rank", type=int, default=0, help="Override LoRA rank/alpha (0 = preset default).")
    parser.add_argument("--save-every", type=int, default=0, help="Override save_every (0 = preset default).")
    parser.add_argument("--sample-every", type=int, default=0, help="Override sample_every (0 = preset default).")
    parser.add_argument("--prompts", type=str, default="", help="Override sample prompts (pipe-separated '|').")
    parser.add_argument("--session", type=str, default=None, help="Explicit Colab session name.")
    parser.add_argument("--max-minutes", type=int, default=90, help="Finite wall-clock timeout in minutes (default: 90).")
    parser.add_argument("--output-dir", type=Path, default=Path("./output"), help="Local output root (default: ./output).")
    parser.add_argument(
        "--copy-to-drive",
        nargs="?",
        const="__ENV__",
        default=None,
        help="Copy downloaded output/<run_name> to <drive>/output/<run_name> (uses GDRIVE_STUDIO_DIR when omitted).",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print config and planned actions without creating a VM.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    if load_dotenv is not None:
        load_dotenv()

    args = parse_args(argv)
    dataset_zip = args.dataset.expanduser().resolve()
    if not dataset_zip.exists() or dataset_zip.suffix.lower() != ".zip":
        print(f"ERROR: --dataset must point to an existing .zip file: {dataset_zip}", file=sys.stderr)
        return 1

    preset_path = REPO_ROOT / "configs" / f"{args.preset.strip()}.yaml"
    dataset_name = dataset_zip.stem
    run_name = args.run_name.strip()
    if not run_name:
        print("ERROR: --run-name cannot be empty.", file=sys.stderr)
        return 1

    try:
        cfg = build_run_config(
            preset_path=preset_path,
            dataset_name=dataset_name,
            run_name=run_name,
            trigger=args.trigger,
            steps=args.steps,
            lr=args.lr,
            rank=args.rank,
            save_every=args.save_every,
            sample_every=args.sample_every,
            prompts=args.prompts,
        )
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    hf_token = os.environ.get("HF_TOKEN", "").strip()
    if is_gated_model(cfg) and not hf_token:
        proc = cfg["config"]["process"][0]
        model_id = proc["model"]["name_or_path"]
        print(
            f"ERROR: Preset '{args.preset}' uses gated model '{model_id}', "
            "but HF_TOKEN is not set in environment or .env.",
            file=sys.stderr,
        )
        return 1

    session = args.session.strip() if args.session and args.session.strip() else sanitize_session_name(run_name)
    local_run_dir = args.output_dir.expanduser().resolve() / run_name
    drive_dir = _resolve_drive_dir(args.copy_to_drive)
    proc = cfg["config"]["process"][0]

    if args.dry_run:
        print("=== DRY RUN (no Colab VM allocated) ===")
        print(f"Session    : {session} (GPU={args.gpu}, min_vram={args.min_vram_gb} GB)")
        print(f"Dataset    : {dataset_zip} -> /content/dataset/{dataset_name}")
        print(f"Preset     : {preset_path} (model={proc['model']['name_or_path']})")
        print(f"HF token   : {'present' if hf_token else 'not set'}")
        print(f"Output dir : {local_run_dir}")
        print(f"Drive copy : {drive_dir / 'output' / run_name if drive_dir else '(disabled)'}")
        print(f"Max mins   : {args.max_minutes}")
        print("\nGenerated run_config.yaml:")
        print(yaml.safe_dump(cfg, sort_keys=False))
        return 0

    try:
        colab_bin = find_colab_bin()
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    session_created = False
    exit_code = 0
    try:
        print(f"[colab] Allocating session '{session}' with GPU={args.gpu} ...", flush=True)
        _run_cmd([colab_bin, "new", "-s", session, "--gpu", args.gpu], check=True)
        session_created = True

        print(f"[colab] Checking GPU VRAM >= {args.min_vram_gb} GB ...", flush=True)
        _exec_script(colab_bin, session, _gpu_check_script(args.min_vram_gb), timeout=120)

        print(f"[colab] Uploading dataset {dataset_zip.name} ...", flush=True)
        _run_cmd([colab_bin, "upload", "-s", session, str(dataset_zip), "/content/dataset.zip"], check=True)

        with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False, encoding="utf-8") as cf:
            yaml.safe_dump(cfg, cf, sort_keys=False)
            tmp_cfg_path = Path(cf.name)
        try:
            print("[colab] Uploading run_config.yaml ...", flush=True)
            _run_cmd([colab_bin, "upload", "-s", session, str(tmp_cfg_path), "/content/run_config.yaml"], check=True)
        finally:
            tmp_cfg_path.unlink(missing_ok=True)

        if hf_token:
            fd, tok_name = tempfile.mkstemp(prefix="hf_tok_")
            tmp_tok_path = Path(tok_name)
            try:
                os.fchmod(fd, 0o600)
                with os.fdopen(fd, "w", encoding="utf-8") as tf:
                    tf.write(hf_token)
                print("[colab] Uploading HF token securely to /content/.hf_token ...", flush=True)
                _run_cmd([colab_bin, "upload", "-s", session, str(tmp_tok_path), "/content/.hf_token"], check=True)
            finally:
                tmp_tok_path.unlink(missing_ok=True)

        print("[colab] Running remote setup (unzip dataset + install ai-toolkit)...", flush=True)
        _exec_script(colab_bin, session, _setup_script(dataset_name), timeout=900)

        print(f"[colab] Starting training for '{run_name}' (max {args.max_minutes}m)...", flush=True)
        _exec_script(colab_bin, session, _train_script(args.max_minutes), timeout=900)

    except KeyboardInterrupt:
        print("\n[colab] Interrupted by user.", file=sys.stderr, flush=True)
        exit_code = 130
    except Exception as exc:
        print(f"\nERROR: {exc}", file=sys.stderr, flush=True)
        exit_code = 1
    finally:
        if session_created:
            try:
                _retrieve_artifacts(
                    colab_bin=colab_bin,
                    session=session,
                    run_name=run_name,
                    local_run_dir=local_run_dir,
                    drive_dir=drive_dir,
                )
            except Exception as art_exc:
                print(f"[artifacts] WARNING: Failed to retrieve some artifacts: {art_exc}", file=sys.stderr, flush=True)
            finally:
                print(f"\n[colab] Stopping session '{session}' to release GPU...", flush=True)
                stop_res = _run_cmd([colab_bin, "stop", "-s", session], check=False)
                if stop_res.returncode != 0:
                    print(
                        f"WARNING: 'colab stop -s {session}' returned {stop_res.returncode}. "
                        "Verify with 'colab sessions' to avoid idle CU charges!",
                        file=sys.stderr,
                        flush=True,
                    )
                else:
                    print(f"[colab] Session '{session}' stopped.", flush=True)

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
