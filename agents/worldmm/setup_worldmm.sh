#!/usr/bin/env bash
set -euo pipefail

# Clone upstream WorldMM (Apache-2.0) at the tested commit and install PBench-VLM integration.
UPSTREAM_REPO="${WORLDMM_UPSTREAM_REPO:-https://github.com/wgcyeo/WorldMM.git}"
UPSTREAM_COMMIT="3a55b65"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TARGET_DIR="${1:-${SCRIPT_DIR}/../../third_party/WorldMM}"

if [ -e "${TARGET_DIR}" ]; then
  echo "Target directory already exists: ${TARGET_DIR}" >&2
  echo "Remove it or pass an alternate target path as \$1." >&2
  exit 1
fi

mkdir -p "$(dirname "${TARGET_DIR}")"
git clone "${UPSTREAM_REPO}" "${TARGET_DIR}"
git -C "${TARGET_DIR}" checkout "${UPSTREAM_COMMIT}"

echo "Applying minimal PBench-VLM compatibility patch..."
git -C "${TARGET_DIR}" apply --check "${SCRIPT_DIR}/upstream.patch"
git -C "${TARGET_DIR}" apply "${SCRIPT_DIR}/upstream.patch"

echo "Installing PBench-VLM worker and OpenAI-compatible adapter overlay..."
cp -R "${SCRIPT_DIR}/overlay/." "${TARGET_DIR}/"

echo ""
echo "WorldMM prepared at: ${TARGET_DIR}"
echo "Next steps:"
echo "  1. Create a Python environment for WorldMM following ${TARGET_DIR}/README.md"
echo "  2. Export WORLDMM_ROOT=\"$(cd "${TARGET_DIR}" && pwd)\""
echo "  3. Export WORLDMM_PYTHON=\"/path/to/worldmm/bin/python\""
echo "  4. Run full-video evaluation with configs/agents/worldmm_vllm.json"
