#!/usr/bin/env bash
set -euo pipefail
mkdir -p "${TMPDIR:-/opt/build-temp}" "${LIAMSAM_RFDETR_CACHE_DIR:-/data/cache/rfdetr}" "${MPLCONFIGDIR:-/data/cache/matplotlib}"
if (( $# == 0 )) || [[ "$1" == -* ]]; then
    exec python -m liam_sam.live "$@"
fi
exec "$@"
