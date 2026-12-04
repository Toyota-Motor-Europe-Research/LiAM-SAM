#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
exec docker build \
    -f "${SCRIPT_DIR}/live-liam_sam.Dockerfile" \
    -t "${IMAGE_TAG:-liam_sam-live}" \
    "$@" \
    "${REPO_ROOT}"
