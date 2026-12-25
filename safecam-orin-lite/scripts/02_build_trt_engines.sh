#!/usr/bin/env bash
# SOP-03. Never build engines on the PC. No service or camera is started here.
set -euo pipefail
cd "$(dirname "$0")/.."
mode=${1:---check}
onnx=models/onnx
case "$mode" in
  --check-candidate|--benchmark-candidate-25w) onnx=models/onnx/rwf-air-v2 ;;
  --check|--benchmark-25w) ;;
  *) echo "Usage: bash scripts/02_build_trt_engines.sh [--check|--check-candidate|--benchmark-25w|--benchmark-candidate-25w]" >&2; exit 2 ;;
esac
echo "ONNX: $onnx"
(
  cd "$onnx"
  test -s MODEL_CARD.md && test -s manifest.json || exit 1
  sums=$(tr -d '\r' < SHA256SUMS)
  [[ $(wc -l <<< "$sums") == 3 ]] || exit 1
  for name in pose_672x384.onnx dyadgcn_lite.onnx yunet_mit.onnx; do
    digest=$(sha256sum "$name")
    grep -Fxq "${digest:0:64}  $name" <<< "$sums" || { echo "Invalid digest $name" >&2; exit 1; }
  done
  sha256sum --strict --check - <<< "$sums"
)
[[ $mode == --benchmark* ]] || exit 0

trt=/usr/src/tensorrt/bin/trtexec
if [[ $(uname -m) != aarch64 || ! -f /etc/nv_tegra_release || ! -x "$trt" ]]; then
  echo "Run only on the destination Jetson Orin." >&2
  exit 1
fi
command -v tegrastats >/dev/null
command -v nvpmodel >/dev/null
nvpmodel -q | tee /dev/stderr | grep -Ei '25[[:space:]_]*W' >/dev/null || {
  echo "Verify the active 25W profile on the target board." >&2; exit 1;
}
mkdir -p models/trt
# Isolate each run. Never overwrite deployed engines.
run=$(mktemp -d models/trt/gate1-XXXXXXXX)
echo "Gate 1 logs and candidate engines: $run"
cp "$onnx/SHA256SUMS" "$run/"
tegrastats --interval 1000 --logfile "$run/tegrastats.log" &
stats=$!
trap 'kill "$stats" 2>/dev/null || true; wait "$stats" 2>/dev/null || true' EXIT
pose="$run/pose_672x384_fp16.engine"
dyad="$run/dyadgcn_lite_fp16.engine"
"$trt" --onnx="$onnx/pose_672x384.onnx" --saveEngine="$pose" --fp16 \
  --minShapes=images:1x3x384x672 --optShapes=images:2x3x384x672 \
  --maxShapes=images:3x3x384x672 --memPoolSize=workspace:1024 \
  --skipInference 2>&1 | tee "$run/build-pose.log"
for b in 1 2 3; do
  "$trt" --loadEngine="$pose" --shapes="images:${b}x3x384x672" \
    --warmUp=2000 --duration=15 --useCudaGraph --percentile=95 \
    2>&1 | tee "$run/pose-b$b.log"
done
"$trt" --onnx="$onnx/dyadgcn_lite.onnx" --saveEngine="$dyad" --fp16 \
  --minShapes=skeleton:1x7x48x17x2 --optShapes=skeleton:2x7x48x17x2 \
  --maxShapes=skeleton:3x7x48x17x2 --memPoolSize=workspace:256 \
  --skipInference 2>&1 | tee "$run/build-dyad.log"
"$trt" --loadEngine="$dyad" --shapes=skeleton:1x7x48x17x2 \
  --warmUp=1000 --duration=10 --percentile=95 2>&1 | tee "$run/dyad-b1.log"
kill -0 "$stats"
test -s "$run/tegrastats.log"
echo "Review p95, RAM, temperature and compare 100 real inputs before deciding camera count."
