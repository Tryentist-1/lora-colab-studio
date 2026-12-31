# LoRA Dataset Pack Spec (`lora-colab-studio` / `ostris/ai-toolkit`)

Guidelines for assembling character LoRA dataset packs (automated curation pipelines or manual assembly) that plug directly into **`lora-colab-studio`** for **Z-Image Turbo**, **Z-Image Base**, and **FLUX.2 Klein 9B** without rework.

---

## 1. Folder Layout & Hygiene

- Put **only** paired `<name>_01.png` (or `.jpg`) + `<name>_01.txt` files inside `images/`.
- No `.webp` files, no duplicate stems (e.g., `img.png` + `img.webp`), no pose-sketch/non-character reference images, and **no orphan `.txt` files** (like `preview_1.txt`) inside `images/`.
- Skip generating trainer-specific configs (`ai-toolkit_*.yaml`, `mflux_*.json`) when targeting `lora-colab-studio` — this repo already maintains the model presets under `configs/`.
- Instead, include a short top-level `PACK.md` containing:
  - `dataset_name` and `trigger_word`
  - A 1-line pipe-separated `SAMPLE_PROMPTS` string using `[trigger]` (ready to paste into Colab Cell 3)
  - Any source or upscale notes
  - A leakage test prompt **without** the trigger word

---

## 2. Image Count, Resolution & Sharpness

- Target **20–30 images** (**25–30** is the sweet spot).
- **Prefer native renders** with short side **>= 768 px** (long side **1024–1536 px**).
- Mix mostly portrait (`2:3`), a few square (`1:1`), and **3–5 landscape (`3:2`)** frames for multi-aspect bucketing (`[512, 768, 1024]`).
- **Avoid upscaling tiny (<512 px) originals with RealESRGAN** — AI upscalers smooth skin texture and freckles and can teach a slightly waxy look if over-represented. Keep upscaled rescues to **<= 10%** of the set (or omit them).
- Reject motion blur, heavy monochrome color casts that wash out skin/freckles, and frames with prominent wall text or watermarks.

---

## 3. Subject & Composition Variety

- **Solo subject in ~95–100% of frames.** Avoid secondary people in frame (e.g., trainers or bystanders) so extra people do not bleed into solo prompts.
- Cover full variety:
  - Framing & angles: tight face close-ups, left/right profiles, 3/4 angles, half-body, and full-body
  - Styling: varied outfits, hairstyles, and expressions
  - Lighting & backgrounds: neutral studio, daylight, golden hour, indoor warm, and moody dark
- **Be intentional about signature accessories (jewelry, glasses, etc.):**
  - If an accessory should be **optional/removable** at inference, include **20–30% of shots without it** and caption it whenever it appears.
  - If an accessory appears in **100% of images**, it will partially bake into the trigger word even if captioned.

---

## 4. Trigger Word & Captions (`.txt`)

- Always use a **unique non-dictionary trigger** (e.g., `sks_v1 woman`, never a common dictionary word like `"jade"` or `"rose"`, which collides with existing visual concepts). Start every `.txt` with `<trigger> <class>, ...`.
- Caption **only what is actually visible** in that exact frame: pose, camera framing, expression, outfit, hairstyle, lighting, and background — describe everything you want to remain changeable.
- **Avoid negative phrasing like `"no glasses"`** in training captions — simply mention `"round silver glasses"` when present and omit it when absent so the `"glasses"` token isn't paired with glasses-free faces.
- Double-check every caption against the final image (e.g., don't caption `"hair spread out"` if her hair is in a bun).

---

## 5. Quick Packaging Command

Run from the root of `lora-colab-studio`:

```bash
.venv/bin/python scripts/prep_dataset.py /path/to/pack/images \
  --name <dataset_name> \
  --trigger <trigger_word> \
  --copy-to-drive
```

This converts any non-standard formats to PNG (compositing alpha onto white and applying EXIF orientation), checks dimensions and filename collisions, verifies triggers using word-boundary matching, writes `prepared_datasets/<dataset_name>.zip`, and optionally copies it to `<GDRIVE_STUDIO_DIR>/datasets/<dataset_name>.zip`.
