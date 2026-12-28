#!/usr/bin/env bash
# TensorRT 10, one 672x384 camera, fixed batch one for all four models.
set -euo pipefail
cd "$(dirname "$0")/../.."
REPO_ROOT="$PWD"
PY="$REPO_ROOT/.venv/bin/python"
TRT_DIR="${REPO_ROOT}/models/trt"
RUNTIME_DIR="${REPO_ROOT}/runtime"
TRTEXEC_BIN="${TRTEXEC_BIN:-/usr/src/tensorrt/bin/trtexec}"

MODE="build"
if [[ "${1:-}" == "--check" ]]; then
  MODE="check"
elif [[ "${1:-}" == "--benchmark-25w" ]]; then
  MODE="benchmark"
elif [[ -n "${1:-}" ]]; then
  echo "[ERROR] Unknown flag: $1. Supported: --check | --benchmark-25w" >&2
  exit 2
fi

REQUIRED_ENGINES=(
  "pose_672x384_fp16.engine"
  "dyadgcn_lite_fp16.engine"
  "videomae_v2_small_fp16.engine"
  "yunet_mit_fp16.engine"
)

resolve_trtexec() {
  if [[ -x "${TRTEXEC_BIN}" ]]; then
    echo "${TRTEXEC_BIN}"
    return 0
  fi
  if command -v trtexec >/dev/null 2>&1; then
    command -v trtexec
    return 0
  fi
  return 1
}

benchmark_25w() {
  local trtexec
  if ! trtexec="$(resolve_trtexec)"; then
    echo "[ERROR] trtexec binary not found. Cannot benchmark outside Jetson/TensorRT environment." >&2
    exit 1
  fi

  "$PY" -m backend.app.ai.trt_pack --check
  mkdir -p "${RUNTIME_DIR}"
  local log_file="${RUNTIME_DIR}/jetson_trt_benchmark_25w.log"

  echo "[INFO] Checking Jetson power mode (expected 25W Super)..."
  if command -v nvpmodel >/dev/null 2>&1; then
    nvpmodel -q | tee "${log_file}"
  else
    echo "[WARN] nvpmodel not available on this host." | tee "${log_file}"
  fi

  for eng in "${REQUIRED_ENGINES[@]}"; do
    echo "============================================================" | tee -a "${log_file}"
    echo "[BENCHMARK] ${eng}" | tee -a "${log_file}"
    "${trtexec}" \
      --loadEngine="${TRT_DIR}/${eng}" \
      --warmUp=500 \
      --iterations=100 \
      --avgRuns=20 2>&1 | tee -a "${log_file}"
  done

  echo "[DONE] Benchmark log saved to ${log_file}."
}


case "$MODE" in
  build) "$PY" -m backend.app.ai.trt_pack ;;
  check) "$PY" -m backend.app.ai.trt_pack --check ;;
  benchmark) benchmark_25w ;;
esac
