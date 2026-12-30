#!/usr/bin/env bash
set -euo pipefail

TARGET_DIR="${1:-/workspace/ComfyUI/models/loras}"
REGISTRY_URL="${REGISTRY_URL:-https://raw.githubusercontent.com/Tryentist-1/lora-colab-studio/main/registry/loras.json}"
SYNC_SCRIPT_URL="${SYNC_SCRIPT_URL:-https://raw.githubusercontent.com/Tryentist-1/lora-colab-studio/main/scripts/sync_loras.py}"
ARCH_FILTER="${ARCH_FILTER:-}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOCAL_SYNC="${SCRIPT_DIR}/sync_loras.py"
TMP_SYNC=""

cleanup() {
  if [[ -n "${TMP_SYNC}" && -f "${TMP_SYNC}" ]]; then
    rm -f "${TMP_SYNC}"
  fi
}
trap cleanup EXIT

if [[ -f "${LOCAL_SYNC}" ]]; then
  SYNC_BIN="${LOCAL_SYNC}"
else
  TMP_SYNC="$(mktemp /tmp/sync_loras.XXXXXX.py)"
  curl -fsSL "${SYNC_SCRIPT_URL}" -o "${TMP_SYNC}"
  SYNC_BIN="${TMP_SYNC}"
fi

CMD=(python3 "${SYNC_BIN}" --target-dir "${TARGET_DIR}" --registry "${REGISTRY_URL}")
if [[ -n "${ARCH_FILTER}" ]]; then
  CMD+=(--arch "${ARCH_FILTER}")
fi

"${CMD[@]}"
