#!/usr/bin/env bash
# Automated Jetson Orin Nano 8GB Super (25W) Installer for ChildWatch (Full Config A)
# Target: Ubuntu/JetPack 6.x on SSD M.2 NVMe, Headless multi-user.target, NO Node.js.
#
# Usage:
#   sudo bash deploy/jetson/install_jetson.sh
#
# Pre-conditions:
#   - Bundle extracted to /opt/childwatch-runtime
#   - 4 ONNX models present in /opt/childwatch-runtime/models/onnx/

set -euo pipefail

APP_DIR="${APP_DIR:-/opt/childwatch-runtime}"
SERVICE_USER="${SERVICE_USER:-safecam}"
MEDIAMTX_VERSION="${MEDIAMTX_VERSION:-v1.9.3}"

if [[ "${EUID}" -ne 0 ]]; then
  echo "[ERROR] Please run as root: sudo bash deploy/jetson/install_jetson.sh" >&2
  exit 1
fi

echo "=== [1/7] Checking hardware storage & power mode ==="
ROOT_DEV="$(findmnt -n -o SOURCE / || true)"
echo "[INFO] Root filesystem device: ${ROOT_DEV}"
if [[ "${ROOT_DEV}" == *mmcblk* ]]; then
  echo "[WARN] Detected microSD root (${ROOT_DEV}). Config A recommends booting OS & SQLite on SSD M.2 NVMe!" >&2
fi

if command -v nvpmodel >/dev/null 2>&1; then
  nvpmodel -q || true
fi

echo "=== [2/7] Installing minimal OS runtime packages (ffmpeg, chrony, curl; NO Node.js) ==="
apt-get update -y
apt-get install -y --no-install-recommends \
  python3-venv python3-pip ffmpeg chrony curl ca-certificates tar
systemctl enable --now chrony || true
chronyc tracking || true

echo "=== [3/7] Creating dedicated least-privilege user '${SERVICE_USER}' ==="
if ! id -u "${SERVICE_USER}" >/dev/null 2>&1; then
  useradd --system --create-home --shell /usr/sbin/nologin --groups video "${SERVICE_USER}"
fi

echo "=== [4/7] Installing MediaMTX (${MEDIAMTX_VERSION}, arm64) ==="
if [[ ! -x /usr/local/bin/mediamtx ]]; then
  TMP_DIR="$(mktemp -d)"
  ARCH="$(uname -m)"
  if [[ "${ARCH}" == "aarch64" ]]; then
    MTX_ARCH="linux_arm64v8"
  else
    MTX_ARCH="linux_amd64"
  fi
  curl -fsSL "https://github.com/bluenviron/mediamtx/releases/download/${MEDIAMTX_VERSION}/mediamtx_${MEDIAMTX_VERSION}_${MTX_ARCH}.tar.gz" \
    -o "${TMP_DIR}/mediamtx.tar.gz"
  tar -xzf "${TMP_DIR}/mediamtx.tar.gz" -C "${TMP_DIR}" mediamtx
  install -m 0755 "${TMP_DIR}/mediamtx" /usr/local/bin/mediamtx
  rm -rf "${TMP_DIR}"
  echo "[OK] Installed /usr/local/bin/mediamtx"
else
  echo "[OK] MediaMTX already installed at /usr/local/bin/mediamtx"
fi

echo "=== [5/7] Setting up Python runtime .venv (no training/, no PyTorch/Ultralytics required) ==="
mkdir -p "${APP_DIR}/runtime"
chown -R "${SERVICE_USER}:${SERVICE_USER}" "${APP_DIR}"
sudo -u "${SERVICE_USER}" bash -lc "
  cd '${APP_DIR}'
  python3 -m venv .venv
  source .venv/bin/activate
  pip install --upgrade pip
  pip install -e ./backend
"
echo "[INFO] Note: For GPU acceleration on JetPack 6, install NVIDIA's Jetson wheel for onnxruntime-gpu into ${APP_DIR}/.venv."

echo "=== [6/7] Installing environment config & TensorRT FP16 engine check ==="
mkdir -p /etc/childwatch
if [[ ! -f /etc/childwatch/childwatch.env ]]; then
  cp "${APP_DIR}/deploy/jetson/env.example" /etc/childwatch/childwatch.env
  chown root:"${SERVICE_USER}" /etc/childwatch/childwatch.env
  chmod 640 /etc/childwatch/childwatch.env
  echo "[ACTION REQUIRED] Edit /etc/childwatch/childwatch.env with your real RTSP camera URL and Telegram/ntfy/Webhook settings."
fi

if [[ -x /usr/src/tensorrt/bin/trtexec ]] || command -v trtexec >/dev/null 2>&1; then
  sudo -u "${SERVICE_USER}" bash "${APP_DIR}/deploy/jetson/02_build_trt_engines.sh"
else
  echo "[WARN] trtexec not found on this host; skipping TRT build."
fi

echo "=== [7/7] Installing systemd units & switching to headless multi-user.target ==="
install -m 0644 "${APP_DIR}/deploy/jetson/systemd/mediamtx.service" /etc/systemd/system/mediamtx.service
install -m 0644 "${APP_DIR}/deploy/jetson/systemd/safecam.service" /etc/systemd/system/safecam.service
systemctl daemon-reload
systemctl enable mediamtx.service safecam.service

echo ""
echo "[DONE] Installation complete!"
echo "Next steps:"
echo "  1. Edit /etc/childwatch/childwatch.env (set SAFECAM_CAMERA_RTSP and optional Telegram/ntfy/Webhook)."
echo "  2. Switch Jetson to headless mode (optional but recommended for 8GB RAM):"
echo "       sudo systemctl set-default multi-user.target"
echo "  3. Start services:"
echo "       sudo systemctl restart mediamtx.service safecam.service"
echo "  4. Verify health & notification channels:"
echo "       curl -s http://127.0.0.1:8000/health"
echo "       curl -s http://127.0.0.1:8000/api/v1/notifications/status"
