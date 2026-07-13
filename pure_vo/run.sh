#!/usr/bin/env bash
# =============================================================
# pure_vo 构建脚本
# =============================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"

mkdir -p "${BUILD_DIR}"
cd "${BUILD_DIR}"

cmake .. -DCMAKE_BUILD_TYPE=Release "$@"
make -j"$(nproc 2>/dev/null || echo 4)"

echo "============================================================"
echo "Build success. Binary: ${BUILD_DIR}/pure_vo"
echo "Run example:"
echo "  ${BUILD_DIR}/pure_vo ${SCRIPT_DIR}/config/default.yaml"
echo "============================================================"
