# lora-colab-studio

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Tryentist-1/lora-colab-studio/blob/main/notebooks/train_lora.ipynb)

Train **Z-Image / Z-Image-Turbo** and **FLUX.2 Klein 9B** LoRAs on **Google Colab Pro** with **`ostris/ai-toolkit`**, inspect checkpoints locally at zero GPU cost, and publish the winning `.safetensors` to **Hugging Face**, **Runware**, **RunPod**, and **Local ComfyUI** in one command.

---

## Architecture

```text
Local Antigravity (Control Plane — $0 GPU)
  │  1. prep_dataset.py -> flat <name>.zip (converts .webp, normalizes captions)
  ▼
Google Drive (MyDrive/lora-studio/datasets/<name>.zip)
  │  2. Unzipped to Colab local SSD (/content/dataset)
  ▼
Google Colab Pro (L4 / A100 + ostris/ai-toolkit)
  │  3. Saves checkpoints every 250 steps + sample grids -> Drive every 5 min
  │  4. Calls runtime.unassign() immediately when finished
  ▼
Local QA (Pick best step visually from Drive samples)
  │  5. publish_lora.py
  ├──► Local ComfyUI  (<COMFYUI_LORAS_DIR>/<arch>/<file>.safetensors)
  ├──► Hugging Face   (public repo: weights + manifest.json + model card + samples)
  ├──► Runware        (modelUpload API -> ready AIR ID for API / ComfyUI-Runware)
  └──► RunPod         (registry/loras.json -> scripts/runpod_boot_sync.sh)
```

---

## Quickstart (Local Antigravity)

### 1. Clone & install local tools
```bash
git clone https://github.com/Tryentist-1/lora-colab-studio.git
cd lora-colab-studio
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-local.txt
# Or install dev dependencies to run the test suite (pytest -v):
pip install -r requirements-dev.txt
cp .env.example .env
```

Fill in `.env`:
- `HF_TOKEN` — Hugging Face **Write** token (accept the gated license for [`black-forest-labs/FLUX.2-klein-base-9B`](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B) before training Klein 9B).
- `HF_USERNAME` — your Hugging Face username/org.
- `RUNWARE_API_KEY` — Runware API key (positive account balance required for `modelUpload`).
- `RUNWARE_ORG_PREFIX` *(optional)* — prefix for auto-generated AIR IDs (e.g., `tryentist`).
- `COMFYUI_LORAS_DIR` *(optional)* — path to your local `ComfyUI/models/loras` directory.
- `GDRIVE_STUDIO_DIR` *(optional)* — local Google Drive Desktop path to `MyDrive/lora-studio`.

### 2. Configure Colab Secrets
Open the [training notebook](https://colab.research.google.com/github/Tryentist-1/lora-colab-studio/blob/main/notebooks/train_lora.ipynb). For **ungated Z-Image Turbo / Z-Image Base**, no secret is required. For **gated `FLUX.2-klein-base-9B`**, accept the model license on Hugging Face first, click the **key icon (Secrets)** in the left sidebar, add `HF_TOKEN`, and toggle **Notebook access** ON.

### 3. Prepare your dataset locally
See [docs/DATASET_SPEC.md](docs/DATASET_SPEC.md) for dataset assembly guidelines (resolution, variety, trigger words, and caption hygiene).

```bash
python3 scripts/prep_dataset.py ./raw_images/my_subject \
  --name my_subject \
  --trigger sks \
  --create-missing-captions \
  --copy-to-drive
```
This converts unsupported formats (`.webp`, `.bmp`, `.tif`, `.tiff`, `.jfif`) to `.png`, strips/normalizes `.txt` captions, checks image dimensions, writes `./prepared_datasets/my_subject.zip`, and copies it to `<GDRIVE_STUDIO_DIR>/datasets/my_subject.zip` (or omit `--copy-to-drive` and upload the zip manually to `MyDrive/lora-studio/datasets/`).

### 4. Train on Google Colab Pro
1. Click the **Open In Colab** badge above.
2. Select **Runtime → Change runtime type → L4** (or **A100** for `flux2_klein_9b_a100`).
3. Fill in the form fields in Cell 3 (`DATASET_NAME`, `PRESET`, `RUN_NAME`, `TRIGGER_WORD`). `DATASET_NAME` also accepts a **comma-separated batch queue** (e.g., `subject_a, subject_b`) to train multiple LoRAs sequentially on one warm GPU before auto-disconnecting (`.zip` suffix and casing are resolved automatically, and blank `RUN_NAME` / `TRIGGER_WORD` auto-detect from `PACK.md` or the first `.txt` caption). Leave numeric fields at `0` / `0.0` and `SAMPLE_PROMPTS` blank to keep the selected preset's YAML defaults (or set explicit values to override; separate multiple prompts with `|`).
4. Run Cells 1 → 4. Keep the browser tab open on Colab Pro; checkpoints sync to Drive every 5 minutes and `runtime.unassign()` disconnects automatically on completion. For debugging a first smoke test, set `DISCONNECT_ON_ERROR = False` in Cell 4 to keep the runtime alive if training errors out.

### 5. Inspect samples & publish the winning checkpoint
Open `MyDrive/lora-studio/output/<RUN_NAME>/samples/` locally and pick the step that looks cleanest (often step 1000–1750 beats the final step). Then run:

```bash
python3 scripts/publish_lora.py \
  --lora "/path/to/my_subject_000001500.safetensors" \
  --arch z-image-turbo \
  --name "My Subject" \
  --version v1 \
  --trigger "sks" \
  --weight 0.8 \
  --samples-dir "/path/to/output/my_subject_v1/samples" \
  --config "/path/to/output/my_subject_v1/run_config.yaml"
```

Preview without making network calls by adding `--dry-run`. To publish a private Hugging Face repo without registering on Runware (since Runware `modelUpload` requires a public download URL), pass `--private-hf --skip-runware`.

After publishing, commit and push the updated registry so RunPod picks it up automatically:
```bash
git add registry/loras.json
git commit -m "Publish My Subject v1"
git push
```

### 6. Sync on RunPod Pods / Serverless
`scripts/sync_loras.py` uses **only the Python standard library** — zero `pip install` needed on RunPod. Add this to your Pod startup command or Network Volume sync:

```bash
curl -fsSL https://raw.githubusercontent.com/Tryentist-1/lora-colab-studio/main/scripts/runpod_boot_sync.sh \
  | bash -s -- /workspace/ComfyUI/models/loras
```

Optionally filter to one architecture with `ARCH_FILTER=z-image-turbo`, or run locally anytime:
```bash
python3 scripts/sync_loras.py --target-dir /path/to/ComfyUI/models/loras
```

---

## Model Cheat Sheet

| Preset (`configs/*.yaml`) | Train Base Model | License / Access | Recommended Colab GPU | Inference Notes (ComfyUI & Runware) |
|---|---|---|---|---|
| `zimage_turbo_l4.yaml` | `Tongyi-MAI/Z-Image-Turbo` (+ `zimage_turbo_training_adapter_v2`) | Apache 2.0 (ungated) | **L4 (24 GB)** | Runware arch: `z-image-turbo`. **8–9 steps, CFG 1.0.** Do **not** load the training adapter at inference. |
| `zimage_base_l4.yaml` | `Tongyi-MAI/Z-Image` | Apache 2.0 (ungated) | **L4 (24 GB)** | Runware arch: `z-image`. **25–30 steps, CFG 3.5–4.0.** No training adapter needed. |
| `flux2_klein_9b_l4.yaml` | `black-forest-labs/FLUX.2-klein-base-9B` (qfloat8) | FLUX Non-Commercial (gated) | **L4 (24 GB)** | Runware arch: `flux-2-klein-9b` or `flux-2-klein-base-9b`. Use **`LoraLoaderModelOnly`** in ComfyUI. Base: 20–50 steps / CFG ~4.0. Distilled: 4 steps / CFG 1.0. |
| `flux2_klein_9b_a100.yaml` | `black-forest-labs/FLUX.2-klein-base-9B` (full bf16, rank 32) | FLUX Non-Commercial (gated) | **A100 (40/80 GB)** | Same inference notes as above. |

> **Trigger word reminder:** All presets keep `cache_text_embeddings: false` so `ai-toolkit` injects `trigger_word` automatically. If you switch `cache_text_embeddings: true` to save VRAM on an L4, include the trigger word directly inside every `.txt` caption file.

---

## Compute-Unit Saving Checklist

- **Prep & QA locally:** Never spend Colab GPU units cropping images, writing captions, or reviewing sample grids.
- **Let Cell 1 guard your GPU:** It aborts immediately if Colab silently assigns a T4 instead of an L4/A100.
- **Stage datasets on local SSD:** Unzipping to `/content/dataset` avoids slow Drive FUSE reads stalling the GPU.
- **Use `uv` for fast installs:** Cuts cold-start setup time while keeping Colab's preinstalled CUDA PyTorch.
- **Keep `AUTO_DISCONNECT = True`:** Calls `drive.flush_and_unmount()` and `runtime.unassign()` automatically after the final blocking `rsync`.
- **Keep the Colab tab open:** On Colab Pro (below Pro+), closing the tab stops execution — keep runs in the 20–45 minute window.

---

## License

Released under the [MIT License](LICENSE).
