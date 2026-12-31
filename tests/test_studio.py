from __future__ import annotations

import ast
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import yaml
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import colab_train  # noqa: E402
import prep_dataset  # noqa: E402
import publish_lora  # noqa: E402
import sync_loras  # noqa: E402


# ---------------------------------------------------------------------------
# 1. YAML Preset Validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "filename,expected_arch,expect_assistant,expect_quantize",
    [
        ("zimage_turbo_l4.yaml", "zimage", True, True),
        ("zimage_base_l4.yaml", "zimage", False, True),
        ("flux2_klein_9b_l4.yaml", "flux2_klein_9b", False, True),
        ("flux2_klein_9b_a100.yaml", "flux2_klein_9b", False, False),
    ],
)
def test_preset_yaml_schema(
    filename: str,
    expected_arch: str,
    expect_assistant: bool,
    expect_quantize: bool,
) -> None:
    path = REPO_ROOT / "configs" / filename
    assert path.exists(), f"Missing preset: {path}"
    data = yaml.safe_load(path.read_text(encoding="utf-8"))

    assert data["job"] == "extension"
    assert data["meta"]["name"] == "[name]"
    proc = data["config"]["process"][0]
    assert proc["type"] == "sd_trainer"
    assert proc["save"]["save_format"] == "safetensors"
    assert proc["train"]["gradient_accumulation"] == 1
    assert "gradient_accumulation_steps" not in proc["train"]
    assert proc["model"]["arch"] == expected_arch
    assert proc["model"]["quantize"] is expect_quantize
    assert proc["network"]["type"] == "lora"

    if expect_assistant:
        assert proc["model"].get("assistant_lora_path")
        assert proc["model"].get("accuracy_recovery_adapter") is None
    else:
        assert not proc["model"].get("assistant_lora_path")


# ---------------------------------------------------------------------------
# 2. Colab Notebook Validation
# ---------------------------------------------------------------------------


def test_colab_notebook_structure_and_syntax() -> None:
    nb_path = REPO_ROOT / "notebooks" / "train_lora.ipynb"
    assert nb_path.exists()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))

    assert nb["nbformat"] == 4
    assert nb["metadata"]["accelerator"] == "GPU"
    assert len(nb["cells"]) >= 5

    full_source = ""
    code_cells = 0
    for cell in nb["cells"]:
        src = "".join(cell["source"])
        full_source += src + "\n"
        if cell["cell_type"] == "code":
            code_cells += 1
            sanitized_lines = [
                f"# {line}" if line.lstrip().startswith(("!", "%")) else line
                for line in src.splitlines()
            ]
            ast.parse("\n".join(sanitized_lines), filename=f"{nb_path.name}:{cell['id']}")

    assert code_cells >= 4
    assert "runtime.unassign()" in full_source
    assert "EXPECTED_MIN_VRAM_GB" in full_source
    assert "importlib.reload(torch)" not in full_source
    assert 'find_spec("hf_transfer")' in full_source
    assert "DISCONNECT_ON_ERROR" in full_source
    assert "PYTHONUNBUFFERED" in full_source
    assert "requirements_base.txt" in full_source
    assert "scipy>=1.14.1" in full_source

    cell1_src = "".join(next(c for c in nb["cells"] if c["id"] == "gpu-guard-auth")["source"])
    assert "continuing without HF login" in cell1_src

    cell3_src = "".join(next(c for c in nb["cells"] if c["id"] == "stage-dataset-config")["source"])
    assert "STEPS = 0" in cell3_src
    assert "LORA_RANK = 0" in cell3_src
    assert "LEARNING_RATE = 0.0" in cell3_src
    assert 'images_subdir = local_dataset / "images"' in cell3_src
    assert 'base_model_id.startswith("black-forest-labs/")' in cell3_src
    assert "BATCH_JOBS" in full_source
    assert "def resolve_dataset_source(" in cell3_src
    assert "def parse_pack_md(" in cell3_src
    assert "def detect_trigger_word(" in cell3_src
    assert (REPO_ROOT / "LICENSE").exists()


@pytest.mark.parametrize(
    "layout,expected_img,expected_txt",
    [
        ({"a.png": b"img", "a.txt": b"cap"}, "a.png", "a.txt"),
        ({"pack/a.png": b"img", "pack/a.txt": b"cap"}, "a.png", "a.txt"),
        ({"PACK.md": b"# pack", "images/a.jpg": b"img", "images/a.txt": b"cap"}, "a.jpg", "a.txt"),
        ({"pack/PACK.md": b"# pack", "pack/images/a.jpg": b"img", "pack/images/a.txt": b"cap"}, "a.jpg", "a.txt"),
    ],
)
def test_colab_flatten_handles_flat_nested_and_pack_images(
    tmp_path: Path,
    layout: dict[str, bytes],
    expected_img: str,
    expected_txt: str,
) -> None:
    import shutil
    import textwrap

    nb_path = REPO_ROOT / "notebooks" / "train_lora.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    cell3_src = "".join(next(c for c in nb["cells"] if c["id"] == "stage-dataset-config")["source"])
    start_marker = "# Remove macOS zip junk if present."
    end_marker = "# Validate staged dataset files."
    raw_block = cell3_src[cell3_src.index(start_marker):cell3_src.index(end_marker)]
    flatten_code = textwrap.dedent("    " + raw_block)

    local_dataset = tmp_path / "dataset"
    local_dataset.mkdir()
    for rel, content in layout.items():
        dest = local_dataset / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(content)

    # Also simulate __MACOSX junk alongside the pack.
    junk = local_dataset / "__MACOSX" / "._a.png"
    junk.parent.mkdir(parents=True, exist_ok=True)
    junk.write_bytes(b"junk")

    exec(flatten_code, {"local_dataset": local_dataset, "shutil": shutil})

    assert (local_dataset / expected_img).read_bytes() == b"img"
    assert (local_dataset / expected_txt).read_bytes() == b"cap"
    assert not (local_dataset / "__MACOSX").exists()
    assert not (local_dataset / "images").exists()


def test_colab_batch_helpers_on_pack_formats(tmp_path: Path) -> None:
    import re

    nb_path = REPO_ROOT / "notebooks" / "train_lora.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    cell3_src = "".join(next(c for c in nb["cells"] if c["id"] == "stage-dataset-config")["source"])
    start_marker = "def resolve_dataset_source("
    end_marker = "DRIVE_ROOT = DRIVE_ROOT.strip()"
    helpers_code = cell3_src[cell3_src.index(start_marker):cell3_src.index(end_marker)]

    ns: dict[str, object] = {"Path": Path, "re": re}
    exec(helpers_code, ns)
    resolve_dataset_source = ns["resolve_dataset_source"]
    parse_pack_md = ns["parse_pack_md"]
    detect_trigger_word = ns["detect_trigger_word"]

    ds_dir = tmp_path / "datasets"
    ds_dir.mkdir()
    (ds_dir / "subjectV1.zip").write_bytes(b"zip1")
    (ds_dir / "char_alpha.zip").write_bytes(b"zip2")

    assert resolve_dataset_source(ds_dir, "subjectv1") == ("subjectV1", ds_dir / "subjectV1.zip", True)
    assert resolve_dataset_source(ds_dir, "char_alpha.zip") == ("char_alpha", ds_dir / "char_alpha.zip", True)

    goblin_pack = tmp_path / "goblin_PACK.md"
    goblin_pack.write_text(
        "- **dataset_name:** `goblin_oc`\n"
        "- **trigger_word:** `goblin_oc`\n\n"
        "## SAMPLE_PROMPTS\n\n"
        "```\n"
        "[trigger] p1 | [trigger] p2 | [trigger] p3 | [trigger] p4 | [trigger] p5\n"
        "```\n",
        encoding="utf-8",
    )
    assert parse_pack_md(goblin_pack, max_prompts=4) == (
        "goblin_oc",
        ["[trigger] p1", "[trigger] p2", "[trigger] p3", "[trigger] p4"],
    )

    hero_pack = tmp_path / "hero_PACK.md"
    hero_pack.write_text(
        "- dataset_name: hero22\n"
        "- trigger_word: hero22\n"
        "- SAMPLE_PROMPTS: [trigger] a | [trigger] b | [trigger] c | [trigger] d | [trigger] e\n",
        encoding="utf-8",
    )
    assert parse_pack_md(hero_pack, max_prompts=4) == (
        "hero22",
        ["[trigger] a", "[trigger] b", "[trigger] c", "[trigger] d"],
    )

    subject_dir = tmp_path / "subject_staged"
    subject_dir.mkdir()
    (subject_dir / "subject_01.txt").write_text("subjectV1 woman, studio portrait", encoding="utf-8")
    assert detect_trigger_word(subject_dir, "subjectV1", None) == "subjectV1"
    assert detect_trigger_word(subject_dir, "subjectV1", "custom_trig") == "custom_trig"


# ---------------------------------------------------------------------------
# 3. prep_dataset.py Tests
# ---------------------------------------------------------------------------


def test_prep_dataset_converts_webp_and_normalizes_captions(tmp_path: Path) -> None:
    src = tmp_path / "raw"
    out = tmp_path / "out"
    drive = tmp_path / "drive"
    src.mkdir()

    # Create a .webp image with existing caption lacking trigger word
    webp_img = Image.new("RGBA", (640, 640), (200, 100, 50, 255))
    webp_img.save(src / "img1.webp", format="WEBP")
    (src / "img1.txt").write_text("  a red mug on a wooden desk  \n", encoding="utf-8")

    # Create a .jpg image without caption
    jpg_img = Image.new("RGB", (512, 768), (20, 80, 140))
    jpg_img.save(src / "img2.jpg", format="JPEG")

    summary = prep_dataset.prepare_dataset(
        source_dir=src,
        out_dir=out,
        name="my_mug",
        trigger="sks",
        create_missing_captions=True,
        min_size=512,
        copy_to_drive=drive,
    )

    assert summary["total_images"] == 2
    assert summary["converted_count"] == 1
    assert summary["captioned_count"] == 2
    assert summary["missing_captions"] == []
    assert summary["small_images"] == []

    zip_path = Path(summary["zip_path"])
    drive_zip = drive / "datasets" / "my_mug.zip"
    assert zip_path.exists()
    assert drive_zip.exists()

    with zipfile.ZipFile(zip_path, "r") as zf:
        names = set(zf.namelist())
        assert names == {"img1.png", "img1.txt", "img2.jpg", "img2.txt"}
        assert zf.read("img1.txt").decode("utf-8").strip() == "sks, a red mug on a wooden desk"
        assert zf.read("img2.txt").decode("utf-8").strip() == "sks"


def test_prep_dataset_word_boundary_trigger() -> None:
    assert prep_dataset.normalize_caption("wooden desk", trigger="sk") == "sk, wooden desk"
    assert prep_dataset.normalize_caption("sk, wooden desk", trigger="sk") == "sk, wooden desk"
    assert prep_dataset.normalize_caption("SK portrait", trigger="sk") == "SK portrait"


def test_prep_dataset_collision_raises(tmp_path: Path) -> None:
    src = tmp_path / "raw"
    out = tmp_path / "out"
    src.mkdir()

    Image.new("RGB", (512, 512), (10, 20, 30)).save(src / "photo.png", format="PNG")
    Image.new("RGB", (512, 512), (40, 50, 60)).save(src / "photo.webp", format="WEBP")

    with pytest.raises(ValueError, match="Filename collision"):
        prep_dataset.prepare_dataset(source_dir=src, out_dir=out, name="colliding")


def test_prep_dataset_rgba_webp_and_exif(tmp_path: Path) -> None:
    src = tmp_path / "raw"
    out = tmp_path / "out"
    src.mkdir()

    # Fully transparent RGBA .webp should composite onto opaque white background
    rgba = Image.new("RGBA", (512, 512), (255, 0, 0, 0))
    rgba.save(src / "alpha.webp", format="WEBP")

    # Orientation 6 (90° CW) on 800x600 image should transpose to 600x800 when converted
    exif_img = Image.new("RGB", (800, 600), (100, 150, 200))
    exif = exif_img.getexif()
    exif[274] = 6  # EXIF Orientation tag
    exif_img.save(src / "rotated.tiff", format="TIFF", exif=exif)

    summary = prep_dataset.prepare_dataset(source_dir=src, out_dir=out, name="rgba_exif")
    assert summary["total_images"] == 2
    assert summary["converted_count"] == 2

    with zipfile.ZipFile(summary["zip_path"], "r") as zf:
        with Image.open(io.BytesIO(zf.read("alpha.png"))) as alpha_out:
            assert alpha_out.mode == "RGB"
            assert alpha_out.getpixel((0, 0)) == (255, 255, 255)
        with Image.open(io.BytesIO(zf.read("rotated.png"))) as rotated_out:
            assert rotated_out.size == (600, 800)


# ---------------------------------------------------------------------------
# 4. publish_lora.py Tests
# ---------------------------------------------------------------------------


def test_build_runware_payload_and_air_validation() -> None:
    payload = publish_lora.build_runware_payload(
        name="Demo LoRA",
        version="v1",
        arch="z-image-turbo",
        download_url="https://huggingface.co/user/demo-lora/resolve/main/demo.safetensors",
        unique_identifier="abc123def4567890",
        default_weight=0.75,
        private=False,
        air="tryentist:demo-lora@1",
        trigger_words="sks",
        task_uuid="11111111-1111-4111-8111-111111111111",
    )
    assert payload["taskType"] == "modelUpload"
    assert payload["category"] == "lora"
    assert payload["type"] == "positive"
    assert payload["architecture"] == "z-image-turbo"
    assert payload["format"] == "safetensors"
    assert payload["air"] == "tryentist:demo-lora@1"
    assert payload["positiveTriggerWords"] == "sks"
    assert payload["defaultWeight"] == 0.75
    assert payload["private"] is False

    # Optional fields omitted cleanly when unset
    minimal = publish_lora.build_runware_payload(
        name="Minimal",
        version="v1",
        arch="flux-2-klein-9b",
        download_url="https://example.com/min.safetensors",
        unique_identifier="0000111122223333",
    )
    assert "air" not in minimal
    assert "positiveTriggerWords" not in minimal

    with pytest.raises(ValueError):
        publish_lora.build_runware_payload(
            name="Bad AIR",
            version="v1",
            arch="z-image",
            download_url="https://example.com/bad.safetensors",
            unique_identifier="deadbeefdeadbeef",
            air="missing-at-version",
        )


def test_publish_lora_dry_run(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    lora_file = tmp_path / "demo.safetensors"
    lora_file.write_bytes(b"fake-safetensors-data")

    rc = publish_lora.main(
        [
            "--lora",
            str(lora_file),
            "--arch",
            "z-image-turbo",
            "--name",
            "Demo Style",
            "--repo",
            "tryentist/demo-style",
            "--trigger",
            "d3m0",
            "--dry-run",
        ]
    )
    assert rc == 0
    captured = capsys.readouterr().out
    assert "DRY RUN" in captured
    assert '"taskType": "modelUpload"' in captured
    assert '"positiveTriggerWords": "d3m0"' in captured


def test_publish_lora_mocked_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    lora_file = tmp_path / "hero_0001500.safetensors"
    lora_bytes = b"safetensors-binary-payload-123"
    lora_file.write_bytes(lora_bytes)

    samples_dir = tmp_path / "samples"
    samples_dir.mkdir()
    (samples_dir / "sample_01.png").write_bytes(b"png1")

    cfg_file = tmp_path / "run_config.yaml"
    cfg_file.write_text("job: extension\n", encoding="utf-8")

    comfy_dir = tmp_path / "ComfyUI" / "models" / "loras"
    registry_path = tmp_path / "registry" / "loras.json"

    monkeypatch.setenv("HF_TOKEN", "hf_test_token")
    monkeypatch.setenv("RUNWARE_API_KEY", "rw_test_key")

    mock_api = MagicMock()
    mock_hf_cls = MagicMock(return_value=mock_api)

    post_responses = [
        MagicMock(
            raise_for_status=MagicMock(),
            json=MagicMock(
                return_value={
                    "data": [
                        {
                            "taskType": "modelUpload",
                            "status": "downloaded",
                            "message": "Downloaded",
                        }
                    ]
                }
            ),
        ),
        MagicMock(
            raise_for_status=MagicMock(),
            json=MagicMock(
                return_value={
                    "data": [
                        {
                            "taskType": "modelUpload",
                            "status": "ready",
                            "message": "Ready",
                            "air": "tryentist:hero-lora@1",
                        }
                    ]
                }
            ),
        ),
    ]

    with (
        patch.object(publish_lora, "HfApi", mock_hf_cls),
        patch.object(publish_lora.requests, "post", side_effect=post_responses) as mock_post,
        patch.object(publish_lora.time, "sleep", return_value=None),
    ):
        rc = publish_lora.main(
            [
                "--lora",
                str(lora_file),
                "--arch",
                "flux-2-klein-9b",
                "--name",
                "Hero Lora",
                "--repo",
                "tryentist/hero-lora",
                "--version",
                "v1",
                "--trigger",
                "h3r0",
                "--air",
                "tryentist:hero-lora@1",
                "--samples-dir",
                str(samples_dir),
                "--config",
                str(cfg_file),
                "--comfy-dir",
                str(comfy_dir),
                "--registry",
                str(registry_path),
            ]
        )

    assert rc == 0
    mock_api.create_repo.assert_called_once_with(
        repo_id="tryentist/hero-lora",
        repo_type="model",
        private=False,
        exist_ok=True,
    )
    uploaded_paths = {call.kwargs["path_in_repo"] for call in mock_api.upload_file.call_args_list}
    assert "hero_0001500.safetensors" in uploaded_paths
    assert "samples/sample_01.png" in uploaded_paths
    assert "run_config.yaml" in uploaded_paths
    assert "manifest.json" in uploaded_paths
    assert "README.md" in uploaded_paths

    assert mock_post.call_count == 2
    assert mock_post.call_args_list[0].kwargs["json"][0]["taskType"] == "modelUpload"
    assert mock_post.call_args_list[1].kwargs["json"][0]["taskType"] == "getResponse"

    copied = comfy_dir / "flux-2-klein-9b" / "hero_0001500.safetensors"
    assert copied.read_bytes() == lora_bytes

    reg = json.loads(registry_path.read_text(encoding="utf-8"))
    assert len(reg["loras"]) == 1
    entry = reg["loras"][0]
    assert entry["runware_air"] == "tryentist:hero-lora@1"
    assert entry["sha256"] == hashlib.sha256(lora_bytes).hexdigest()


@pytest.mark.parametrize("dry_run", [False, True])
def test_publish_lora_private_hf_requires_skip_runware(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    dry_run: bool,
) -> None:
    lora_file = tmp_path / "priv.safetensors"
    lora_file.write_bytes(b"fake-safetensors")
    args = [
        "--lora",
        str(lora_file),
        "--arch",
        "z-image-turbo",
        "--name",
        "Private LoRA",
        "--repo",
        "tryentist/private-lora",
        "--private-hf",
    ]
    if dry_run:
        args.append("--dry-run")

    rc = publish_lora.main(args)
    assert rc == 1
    assert "--skip-runware" in capsys.readouterr().err


def test_publish_lora_private_hf_with_skip_runware(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lora_file = tmp_path / "priv.safetensors"
    lora_file.write_bytes(b"private-safetensors-data")
    registry_path = tmp_path / "registry" / "loras.json"
    monkeypatch.setenv("HF_TOKEN", "hf_test_token")

    mock_api = MagicMock()
    mock_hf_cls = MagicMock(return_value=mock_api)

    with (
        patch.object(publish_lora, "HfApi", mock_hf_cls),
        patch.object(publish_lora.requests, "post") as mock_post,
    ):
        rc = publish_lora.main(
            [
                "--lora",
                str(lora_file),
                "--arch",
                "z-image-turbo",
                "--name",
                "Private LoRA",
                "--repo",
                "tryentist/private-lora",
                "--private-hf",
                "--skip-runware",
                "--skip-local-copy",
                "--registry",
                str(registry_path),
            ]
        )

    assert rc == 0
    mock_api.create_repo.assert_called_once_with(
        repo_id="tryentist/private-lora",
        repo_type="model",
        private=True,
        exist_ok=True,
    )
    mock_post.assert_not_called()


# ---------------------------------------------------------------------------
# 5. sync_loras.py Tests
# ---------------------------------------------------------------------------


class _FakeHTTPResponse(io.BytesIO):
    def __enter__(self) -> "_FakeHTTPResponse":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


def test_sync_loras_downloads_verifies_and_skips(tmp_path: Path) -> None:
    payload = b"mock-lora-weights-content"
    expected_sha = hashlib.sha256(payload).hexdigest()

    registry = {
        "loras": [
            {
                "name": "Test Z-Image",
                "version": "v1",
                "arch": "z-image-turbo",
                "filename": "test_z.safetensors",
                "hf_url": "https://huggingface.co/test/test-z/resolve/main/test_z.safetensors",
                "sha256": expected_sha,
            },
            {
                "name": "Test Klein",
                "version": "v1",
                "arch": "flux-2-klein-9b",
                "filename": "test_k.safetensors",
                "hf_url": "https://huggingface.co/test/test-k/resolve/main/test_k.safetensors",
                "sha256": expected_sha,
            },
        ]
    }
    reg_file = tmp_path / "loras.json"
    reg_file.write_text(json.dumps(registry), encoding="utf-8")
    target = tmp_path / "loras"

    with patch.object(
        sync_loras.urllib.request,
        "urlopen",
        side_effect=lambda req, timeout=120: _FakeHTTPResponse(payload),
    ) as mock_open:
        stats1 = sync_loras.sync_loras(
            target_dir=target,
            registry_source=str(reg_file),
            arch_filter="z-image-turbo",
        )
        assert stats1 == {"downloaded": 1, "skipped": 0, "filtered": 1}
        assert mock_open.call_count == 1
        assert (target / "z-image-turbo" / "test_z.safetensors").read_bytes() == payload

        # Second run skips already-synced file matching SHA-256
        stats2 = sync_loras.sync_loras(
            target_dir=target,
            registry_source=str(reg_file),
            arch_filter="z-image-turbo",
        )
        assert stats2 == {"downloaded": 0, "skipped": 1, "filtered": 1}
        assert mock_open.call_count == 1


# ---------------------------------------------------------------------------
# 6. colab_train.py Tests
# ---------------------------------------------------------------------------


def test_colab_train_build_run_config_preserves_and_overrides() -> None:
    a100_preset = REPO_ROOT / "configs" / "flux2_klein_9b_a100.yaml"
    cfg_default = colab_train.build_run_config(
        preset_path=a100_preset,
        dataset_name="demoV1",
        run_name="demo_a100_v1",
        trigger="demoV1",
        steps=0,
        lr=0.0,
        rank=0,
        save_every=0,
        sample_every=0,
        prompts="",
    )
    proc_def = cfg_default["config"]["process"][0]
    assert cfg_default["config"]["name"] == "demo_a100_v1"
    assert proc_def["training_folder"] == "/content/output"
    assert proc_def["datasets"][0]["folder_path"] == "/content/dataset/demoV1"
    assert proc_def["trigger_word"] == "demoV1"
    assert proc_def["train"]["steps"] == 2000
    assert proc_def["network"]["linear"] == 32
    assert proc_def["network"]["linear_alpha"] == 32

    cfg_override = colab_train.build_run_config(
        preset_path=a100_preset,
        dataset_name="demoV1",
        run_name="demo_a100_v2",
        trigger="demoV2",
        steps=1500,
        lr=5e-5,
        rank=16,
        save_every=500,
        sample_every=500,
        prompts="[trigger] portrait | [trigger] full body",
    )
    proc_ov = cfg_override["config"]["process"][0]
    assert proc_ov["trigger_word"] == "demoV2"
    assert proc_ov["train"]["steps"] == 1500
    assert proc_ov["train"]["lr"] == 5e-5
    assert proc_ov["network"]["linear"] == 16
    assert proc_ov["network"]["linear_alpha"] == 16
    assert proc_ov["save"]["save_every"] == 500
    assert proc_ov["sample"]["sample_every"] == 500
    assert proc_ov["sample"]["prompts"] == ["[trigger] portrait", "[trigger] full body"]

    setup_src = colab_train._setup_script("demo")
    assert "requirements_base.txt" in setup_src
    assert "scipy>=1.14.1" in setup_src
    assert 'images_subdir = local_dataset / "images"' in setup_src


def test_colab_train_dry_run(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    ds_zip = tmp_path / "demo.zip"
    with zipfile.ZipFile(ds_zip, "w") as zf:
        zf.writestr("a.txt", "sks")

    with patch.object(colab_train.subprocess, "run") as mock_run:
        rc = colab_train.main(
            [
                "--dataset",
                str(ds_zip),
                "--preset",
                "zimage_turbo_l4",
                "--run-name",
                "demo",
                "--trigger",
                "sks",
                "--dry-run",
            ]
        )

    assert rc == 0
    assert "DRY RUN" in capsys.readouterr().out
    mock_run.assert_not_called()


def test_colab_train_gated_model_requires_hf_token(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    ds_zip = tmp_path / "demo.zip"
    with zipfile.ZipFile(ds_zip, "w") as zf:
        zf.writestr("a.txt", "sks")

    monkeypatch.setenv("HF_TOKEN", "")
    with (
        patch.object(colab_train, "load_dotenv", lambda: None),
        patch.object(colab_train.subprocess, "run") as mock_run,
    ):
        rc = colab_train.main(
            [
                "--dataset",
                str(ds_zip),
                "--preset",
                "flux2_klein_9b_l4",
                "--run-name",
                "gated_demo",
                "--trigger",
                "sks",
            ]
        )

    assert rc == 1
    assert "HF_TOKEN" in capsys.readouterr().err
    mock_run.assert_not_called()
