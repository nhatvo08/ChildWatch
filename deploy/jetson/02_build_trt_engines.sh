#!/usr/bin/env bash
# Build & benchmark TensorRT FP16 engines on NVIDIA Jetson Orin Nano 8GB Super (25W)
# Supports all 4 Full Config A ONNX models:
#   1. pose_672x384.onnx       (dynamic batch 1..3, 3x384x672)
#   2. dyadgcn_lite.onnx       (dynamic batch 1..3)
#   3. videomae_v2_small.onnx  (fixed batch 1, 3x16x224x224)
#   4. yunet_mit.onnx          (fixed batch 1, 3x320x320)
#
# Usage:
#   bash deploy/jetson/02_build_trt_engines.sh
#   bash deploy/jetson/02_build_trt_engines.sh --check
#   bash deploy/jetson/02_build_trt_engines.sh --benchmark-25w

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
ONNX_DIR="${REPO_ROOT}/models/onnx"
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

REQUIRED_ONNX=(
  "pose_672x384.onnx"
  "dyadgcn_lite.onnx"
  "videomae_v2_small.onnx"
  "yunet_mit.onnx"
)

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

verify_onnx_pack() {
  echo "[INFO] Checking required 4 ONNX models in ${ONNX_DIR}..."
  local missing=0
  for model in "${REQUIRED_ONNX[@]}"; do
    if [[ ! -f "${ONNX_DIR}/${model}" ]]; then
      echo "[MISSING] ${ONNX_DIR}/${model}" >&2
      missing=1
    else
      echo "[OK] Found ${model} ($(stat -c%s "${ONNX_DIR}/${model}" 2>/dev/null || wc -c < "${ONNX_DIR}/${model}") bytes)"
    fi
  done

  if [[ ! -f "${ONNX_DIR}/fusion_config.json" ]]; then
    echo "[WARN] fusion_config.json not found in ${ONNX_DIR}" >&2
  else
    echo "[OK] Found fusion_config.json"
  fi

  if [[ -f "${ONNX_DIR}/SHA256SUMS" ]]; then
    echo "[INFO] Verifying SHA256SUMS..."
    (cd "${ONNX_DIR}" && sha256sum -c SHA256SUMS)
  else
    echo "[WARN] SHA256SUMS not found in ${ONNX_DIR}" >&2
  fi

  return "${missing}"
}

check_engines() {
  echo "[INFO] Checking built TensorRT FP16 engines in ${TRT_DIR}..."
  local missing=0
  for eng in "${REQUIRED_ENGINES[@]}"; do
    if [[ ! -f "${TRT_DIR}/${eng}" ]]; then
      echo "[MISSING] ${TRT_DIR}/${eng}" >&2
      missing=1
    else
      echo "[OK] Found ${eng}"
    fi
  done
  return "${missing}"
}

build_all_engines() {
  local trtexec
  if ! trtexec="$(resolve_trtexec)"; then
    echo "[ERROR] trtexec binary not found. Run this script on Jetson Orin Nano with TensorRT installed." >&2
    exit 1
  fi

  verify_onnx_pack
  mkdir -p "${TRT_DIR}"

  echo "[1/4] Building pose_672x384_fp16.engine (FP16, dynamic batch 1..3)..."
  "${trtexec}" \
    --onnx="${ONNX_DIR}/pose_672x384.onnx" \
    --saveEngine="${TRT_DIR}/pose_672x384_fp16.engine" \
    --fp16 \
    --memPoolSize=workspace:1024MiB \
    --minShapes=images:1x3x384x672 \
    --optShapes=images:1x3x384x672 \
    --maxShapes=images:3x3x384x672 \
    --skipInference

  echo "[2/4] Building dyadgcn_lite_fp16.engine (FP16, dynamic batch 1..3)..."
  "${trtexec}" \
    --onnx="${ONNX_DIR}/dyadgcn_lite.onnx" \
    --saveEngine="${TRT_DIR}/dyadgcn_lite_fp16.engine" \
    --fp16 \
    --memPoolSize=workspace:512MiB \
    --minShapes=skeleton:1x3x38x17x2 \
    --optShapes=skeleton:1x3x38x17x2 \
    --maxShapes=skeleton:3x3x38x17x2 \
    --skipInference

  echo "[3/4] Building videomae_v2_small_fp16.engine (FP16, fixed batch 1)..."
  "${trtexec}" \
    --onnx="${ONNX_DIR}/videomae_v2_small.onnx" \
    --saveEngine="${TRT_DIR}/videomae_v2_small_fp16.engine" \
    --fp16 \
    --memPoolSize=workspace:1536MiB \
    --skipInference

  echo "[4/4] Building yunet_mit_fp16.engine (FP16, fixed batch 1)..."
  "${trtexec}" \
    --onnx="${ONNX_DIR}/yunet_mit.onnx" \
    --saveEngine="${TRT_DIR}/yunet_mit_fp16.engine" \
    --fp16 \
    --memPoolSize=workspace:512MiB \
    --skipInference

  echo "[DONE] All 4 TensorRT FP16 engines built in ${TRT_DIR}."
}

benchmark_25w() {
  local trtexec
  if ! trtexec="$(resolve_trtexec)"; then
    echo "[ERROR] trtexec binary not found. Cannot benchmark outside Jetson/TensorRT environment." >&2
    exit 1
  fi

  check_engines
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

case "${MODE}" in
  check)
    verify_onnx_pack
    if check_engines; then
      echo "[OK] Both ONNX pack and TensorRT FP16 engines are present."
    else
      echo "[INFO] ONNX pack OK; TensorRT FP16 engines not built yet on this host."
    fi
    ;;
  build)
    build_all_engines
    ;;
  benchmark)
    benchmark_25w
    ;;
esac
