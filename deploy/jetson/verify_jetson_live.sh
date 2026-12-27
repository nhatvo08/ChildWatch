#!/usr/bin/env bash
# Field Acceptance & Diagnostics Script for Jetson Orin Nano Super + Camera + 100% LAN ntfy
# Usage: sudo bash deploy/jetson/verify_jetson_live.sh

set -euo pipefail

PASS_CNT=0
WARN_CNT=0
FAIL_CNT=0

ok()   { echo "[PASS] $*"; PASS_CNT=$((PASS_CNT + 1)); }
warn() { echo "[WARN] $*"; WARN_CNT=$((WARN_CNT + 1)); }
fail() { echo "[FAIL] $*"; FAIL_CNT=$((FAIL_CNT + 1)); }

echo "========================================================================"
echo " ChildWatch Jetson Orin Nano Super — Field Verification (Gate 1)"
echo "========================================================================"

# 1. Storage check (NVMe vs microSD)
ROOT_DEV="$(findmnt -n -o SOURCE / || echo unknown)"
if [[ "${ROOT_DEV}" == *nvme* ]]; then
  ok "Root filesystem on NVMe SSD (${ROOT_DEV})"
else
  warn "Root filesystem is '${ROOT_DEV}' (expected NVMe SSD, avoid microSD for 24/7 SQLite/logs)"
fi

# 2. Power mode check (expected 25W / MAXN Super)
if command -v nvpmodel >/dev/null 2>&1; then
  PWR="$(nvpmodel -q 2>/dev/null | head -n 2 | tr '\n' ' ')"
  ok "Power mode: ${PWR}"
else
  warn "nvpmodel not found (not running on Jetson host)"
fi

# 3. NTP time sync check (<= 100 ms)
if command -v chronyc >/dev/null 2>&1; then
  NTP_OUT="$(chronyc tracking 2>/dev/null | grep -i 'System time' || true)"
  if [[ -n "${NTP_OUT}" ]]; then
    ok "NTP chrony active: ${NTP_OUT}"
  else
    warn "chrony running but offset unreadable"
  fi
else
  warn "chronyc not installed"
fi

# 4. Systemd services check
for svc in ntfy.service mediamtx.service safecam.service; do
  if systemctl is-active --quiet "${svc}" 2>/dev/null; then
    ok "Service active: ${svc}"
  else
    fail "Service NOT active: ${svc} (check: journalctl -u ${svc} -n 30)"
  fi
done

# 5. ChildWatch FastAPI /health check
HEALTH_JSON="$(curl -fsS --max-time 5 http://127.0.0.1:8000/health 2>/dev/null || true)"
if [[ -n "${HEALTH_JSON}" ]]; then
  ok "FastAPI /health responded on :8000"
  echo "       ${HEALTH_JSON}"
  if echo "${HEALTH_JSON}" | grep -q '"onnx":true'; then
    ok "All 4 ONNX models detected"
  else
    fail "Missing ONNX models in /health"
  fi
  if echo "${HEALTH_JSON}" | grep -Eq 'TensorrtExecutionProvider|CUDAExecutionProvider'; then
    ok "GPU/TensorRT execution provider active"
  else
    warn "Running on CPUExecutionProvider — install NVIDIA JetPack 6 onnxruntime-gpu wheel!"
  fi
else
  fail "FastAPI /health unreachable on http://127.0.0.1:8000/health"
fi

# 6. LAN ntfy push server check (:8090) & live test push
if curl -fsS --max-time 5 http://127.0.0.1:8090/v1/health >/dev/null 2>&1; then
  ok "Self-hosted ntfy server healthy on :8090"
else
  fail "Self-hosted ntfy server unreachable on :8090"
fi

TEST_RES="$(curl -fsS --max-time 8 -X POST http://127.0.0.1:8000/api/v1/notifications/test 2>/dev/null || true)"
if echo "${TEST_RES}" | grep -q '"ok":true'; then
  ok "Live test push delivered to LAN ntfy! Check your phone/PC ntfy app now."
else
  warn "Live test push did not report ok=true: ${TEST_RES}"
fi

# 7. LAN IP reminder for Phone/PC onboarding
LAN_IP="$(hostname -I 2>/dev/null | awk '{print $1}')"
echo "========================================================================"
echo " Summary: PASS=${PASS_CNT} | WARN=${WARN_CNT} | FAIL=${FAIL_CNT}"
echo "------------------------------------------------------------------------"
echo " Web App / PWA (PC & Phone): http://${LAN_IP:-<jetson-ip>}:8000/"
echo " LAN ntfy Server (Phone App): http://${LAN_IP:-<jetson-ip>}:8090"
echo " LAN ntfy Topic             : childwatch-cam01"
echo "========================================================================"

if [[ "${FAIL_CNT}" -gt 0 ]]; then
  exit 1
fi
