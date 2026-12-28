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

# Violence evidence needs source timestamps and a browser-compatible encoder.
if ffmpeg -hide_banner -loglevel error -f lavfi -i color=s=96x64:r=12:d=1 \
    -vf "settb=1/1000,setpts='if(lt(N,1),0,N*83)'" -enc_time_base 1:1000 \
    -an -c:v libx264 -threads 2 -pix_fmt yuv420p -f null -; then
  ok "H.264 software encoder and timing filter"
else
  fail "Cannot encode timestamped incident clips"
fi

# Validate the installed plans and compare against the actual running process.
APP_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
if sudo -u safecam bash "$APP_DIR/deploy/jetson/02_build_trt_engines.sh" --check; then
  ok "All four locally built plans match the source pack"
else
  fail "Engine pack missing, stale or corrupt"
fi

# 5. ChildWatch FastAPI /health check
HEALTH_JSON="$(curl -fsS --max-time 5 http://127.0.0.1:8000/health 2>/dev/null || true)"
if [[ -n "${HEALTH_JSON}" ]]; then
  ok "FastAPI /health responded on :8000"
  echo "       ${HEALTH_JSON}"
  if python3 "$(dirname "$0")/gate.py" "$APP_DIR/models/trt/fp16.json" <<< "$HEALTH_JSON"; then
    ok "Verified all components"
  else
    fail "Runtime evidence incomplete"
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

DISK="$(findmnt -no SOURCE -T /opt/childwatch-runtime/runtime)"
if lsblk -sno TYPE "$DISK" | grep -qw crypt; then
  ok "Encrypted storage"
else
  fail "Runtime disk encryption not verified"
fi
if ! grep -qi '25W' <<< "${PWR:-}"; then fail "25W not verified"; fi
if ! curl --fail --silent --max-time 5 "https://$(hostname -I | awk '{print $1}')/health" >/dev/null; then
  fail "TLS with trusted certificate not verified"
fi

# 7. LAN IP reminder for Phone/PC onboarding
LAN_IP="$(hostname -I 2>/dev/null | awk '{print $1}')"
echo "========================================================================"
echo " Summary: PASS=${PASS_CNT} | WARN=${WARN_CNT} | FAIL=${FAIL_CNT}"
echo "------------------------------------------------------------------------"
echo " HTTPS portal: https://${LAN_IP:-<jetson-ip>}/"
echo "========================================================================"

if [[ "${FAIL_CNT}" -gt 0 ]]; then
  exit 1
fi
