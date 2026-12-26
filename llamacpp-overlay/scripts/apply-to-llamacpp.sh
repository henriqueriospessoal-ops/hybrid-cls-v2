#!/usr/bin/env bash
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Apply the Hybrid CLS-v2 C++/HIP overlay onto a llama.cpp or llama-cpp-rdna-boosts checkout.

set -euo pipefail

usage() {
    cat <<'EOF'
Usage:
  ./apply-to-llamacpp.sh <path-to-llama.cpp-repo> [--with-gpu-reduce]

Options:
  --with-gpu-reduce   Also apply patches/0001-gpu-logits-reduce.patch
                      (adds the minimal 49-line llama_set_logits_dev_cb hook
                      to include/llama.h and src/llama-context.{h,cpp};
                      zero changes in ggml/).
EOF
}

if [[ $# -lt 1 ]]; then
    usage
    exit 1
fi

TARGET=""
WITH_GPU_REDUCE=0

for arg in "$@"; do
    case "$arg" in
        --with-gpu-reduce)
            WITH_GPU_REDUCE=1
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            if [[ -z "$TARGET" ]]; then
                TARGET="$arg"
            else
                echo "Error: unexpected argument '$arg'" >&2
                usage
                exit 1
            fi
            ;;
    esac
done

if [[ -z "$TARGET" ]]; then
    echo "Error: target llama.cpp directory is required." >&2
    usage
    exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OVERLAY_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
SRC_TOOLS_DIR="${OVERLAY_DIR}/tools/cls-v2"
PATCH_FILE="${OVERLAY_DIR}/patches/0001-gpu-logits-reduce.patch"

if [[ ! -d "$TARGET" ]]; then
    echo "Error: target directory does not exist: $TARGET" >&2
    exit 1
fi

if [[ ! -f "${TARGET}/tools/CMakeLists.txt" || ! -f "${TARGET}/include/llama.h" ]]; then
    echo "Error: '$TARGET' does not look like a llama.cpp checkout (missing tools/CMakeLists.txt or include/llama.h)." >&2
    exit 1
fi

echo "[cls-v2-overlay] Copying tools/cls-v2/ -> ${TARGET}/tools/cls-v2/"
rm -rf "${TARGET}/tools/cls-v2"
cp -a "${SRC_TOOLS_DIR}" "${TARGET}/tools/cls-v2"

if grep -qE '^[[:space:]]*add_subdirectory\(cls-v2\)' "${TARGET}/tools/CMakeLists.txt"; then
    echo "[cls-v2-overlay] tools/CMakeLists.txt already includes add_subdirectory(cls-v2); skipping."
else
    echo "[cls-v2-overlay] Appending add_subdirectory(cls-v2) to ${TARGET}/tools/CMakeLists.txt"
    printf '\nadd_subdirectory(cls-v2)\n' >> "${TARGET}/tools/CMakeLists.txt"
fi

if [[ "$WITH_GPU_REDUCE" -eq 1 ]]; then
    if grep -q 'llama_set_logits_dev_cb' "${TARGET}/include/llama.h"; then
        echo "[cls-v2-overlay] llama_set_logits_dev_cb already present in include/llama.h; skipping patch."
    else
        echo "[cls-v2-overlay] Applying ${PATCH_FILE} to ${TARGET}"
        if [[ -e "${TARGET}/.git" ]]; then
            git -C "${TARGET}" apply --check "${PATCH_FILE}"
            git -C "${TARGET}" apply "${PATCH_FILE}"
        else
            patch -d "${TARGET}" -p1 --dry-run < "${PATCH_FILE}"
            patch -d "${TARGET}" -p1 < "${PATCH_FILE}"
        fi
        echo "[cls-v2-overlay] Patch applied cleanly (zero changes in ggml/)."
    fi
else
    echo "[cls-v2-overlay] --with-gpu-reduce not set; skipping include/src patch (CPU logits reduction mode)."
fi

echo "[cls-v2-overlay] Done."
