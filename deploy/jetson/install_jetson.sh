#!/usr/bin/env bash
# Automated Installer for NVIDIA Jetson Orin Nano Super Developer Kit (8GB, 25W/MAXN Super)
# Target: JetPack 6.1/6.2 (Ubuntu 22.04, Python 3.10+), SSD M.2 NVMe, Headless, NO Node.js.
# Includes: MediaMTX (RTSP proxy), Self-Hosted ntfy (100% LAN push :8090), ChildWatch FastAPI (:8000).
#
# Usage:
#   sudo bash deploy/jetson/install_jetson.sh

set -euo pipefail

APP_DIR="${APP_DIR:-/opt/childwatch-runtime}"
SERVICE_USER="${SERVICE_USER:-safecam}"
MEDIAMTX_VERSION="${MEDIAMTX_VERSION:-v1.9.3}"
NTFY_VERSION="${NTFY_VERSION:-2.11.0}"

if [[ "${EUID}" -ne 0 ]]; then
  echo "[ERROR] Please run as root: sudo bash deploy/jetson/install_jetson.sh" >&2
  exit 1
fi

ARCH="$(uname -m)"
if [[ "${ARCH}" == "aarch64" ]]; then
  MTX_ARCH="linux_arm64v8"
  NTFY_ARCH="linux_arm64"
else
  MTX_ARCH="linux_amd64"
  NTFY_ARCH="linux_amd64"
fi

echo "=== [1/8] Checking NVMe storage & Jetson Orin Nano Super power mode ==="
ROOT_DEV="$(findmnt -n -o SOURCE / || true)"
echo "[INFO] Root filesystem device: ${ROOT_DEV}"
if [[ "${ROOT_DEV}" == *mmcblk* ]]; then
  echo "[WARN] Root is on microSD (${ROOT_DEV}). Full Config A strongly recommends booting JetPack 6 on SSD M.2 NVMe!" >&2
fi
if command -v nvpmodel >/dev/null 2>&1; then
  nvpmodel -q || true
fi

echo "=== [2/8] Installing minimal OS packages (ffmpeg, chrony, GStreamer tools; NO Node.js) ==="
apt-get update -y
apt-get install -y --no-install-recommends \
  python3-venv python3-pip python3-opencv nginx ffmpeg chrony curl ca-certificates tar
systemctl enable --now chrony || true
chronyc tracking || true

echo "=== [3/8] Creating dedicated least-privilege service user '${SERVICE_USER}' ==="
if ! id -u "${SERVICE_USER}" >/dev/null 2>&1; then
  useradd --system --create-home --shell /usr/sbin/nologin --groups video "${SERVICE_USER}"
fi

echo "=== [4/8] Installing MediaMTX (${MEDIAMTX_VERSION}, ${MTX_ARCH}) ==="
if [[ ! -x /usr/local/bin/mediamtx ]]; then
  TMP_MTX="$(mktemp -d)"
  curl -fsSL "https://github.com/bluenviron/mediamtx/releases/download/${MEDIAMTX_VERSION}/mediamtx_${MEDIAMTX_VERSION}_${MTX_ARCH}.tar.gz" \
    -o "${TMP_MTX}/mediamtx.tar.gz"
  tar -xzf "${TMP_MTX}/mediamtx.tar.gz" -C "${TMP_MTX}" mediamtx
  install -m 0755 "${TMP_MTX}/mediamtx" /usr/local/bin/mediamtx
  rm -rf "${TMP_MTX}"
  echo "[OK] Installed /usr/local/bin/mediamtx"
else
  echo "[OK] MediaMTX already installed at /usr/local/bin/mediamtx"
fi

echo "=== [5/8] Installing self-hosted ntfy (${NTFY_VERSION}, ${NTFY_ARCH}) for 100% LAN alerts ==="
if [[ ! -x /usr/local/bin/ntfy ]]; then
  TMP_NTFY="$(mktemp -d)"
  curl -fsSL "https://github.com/binwiederhier/ntfy/releases/download/v${NTFY_VERSION}/ntfy_${NTFY_VERSION}_${NTFY_ARCH}.tar.gz" \
    -o "${TMP_NTFY}/ntfy.tar.gz"
  tar -xzf "${TMP_NTFY}/ntfy.tar.gz" -C "${TMP_NTFY}" --strip-components=1 "ntfy_${NTFY_VERSION}_${NTFY_ARCH}/ntfy"
  install -m 0755 "${TMP_NTFY}/ntfy" /usr/local/bin/ntfy
  rm -rf "${TMP_NTFY}"
  echo "[OK] Installed /usr/local/bin/ntfy"
else
  echo "[OK] ntfy already installed at /usr/local/bin/ntfy"
fi

echo "=== [6/8] Creating Python runtime .venv (JetPack 6 Python 3.10+ compatible, NO Node.js/PyTorch) ==="
mkdir -p "${APP_DIR}/runtime" "${APP_DIR}/runtime/ntfy_attachments" "${APP_DIR}/models/trt/ort_cache"
chown -R "${SERVICE_USER}:${SERVICE_USER}" "${APP_DIR}"
sudo -u "${SERVICE_USER}" bash -lc "
  cd '${APP_DIR}'
  python3 -m venv --system-site-packages .venv
  source .venv/bin/activate
  pip install --upgrade pip
  pip install -r deploy/jetson/requirements-jetson.txt
  pip install --no-deps -e ./backend
"

sudo -u "${SERVICE_USER}" "${APP_DIR}/.venv/bin/python" -c "import cv2,re; assert re.search(r'GStreamer:\s+YES',cv2.getBuildInformation()), 'OpenCV requires GStreamer'; assert hasattr(cv2,'FaceDetectorYN')"
echo "[INFO] Checking onnxruntime GPU/TensorRT providers inside .venv..."
if ! sudo -u "${SERVICE_USER}" "${APP_DIR}/.venv/bin/python" -c "import onnxruntime as ort; p = ort.get_available_providers(); print('ORT providers:', p); assert 'CUDAExecutionProvider' in p or 'TensorrtExecutionProvider' in p" 2>/dev/null; then
  echo "[ACTION REQUIRED] onnxruntime-gpu for JetPack 6 is not yet installed in ${APP_DIR}/.venv."
  echo "  Install the matching JetPack 6 wheel from NVIDIA Jetson AI Lab, e.g.:"
  echo "    sudo -u ${SERVICE_USER} ${APP_DIR}/.venv/bin/pip install --no-cache-dir onnxruntime-gpu --index-url https://pypi.jetson-ai-lab.io/jp6/cu126"
fi

echo "=== [7/8] Installing /etc/childwatch config files & checking 4 ONNX/TRT models ==="
mkdir -p /etc/childwatch
if [[ ! -f /etc/childwatch/childwatch.env ]]; then
  cp "${APP_DIR}/deploy/jetson/env.example" /etc/childwatch/childwatch.env
  chown root:"${SERVICE_USER}" /etc/childwatch/childwatch.env
  chmod 640 /etc/childwatch/childwatch.env
  echo "[ACTION REQUIRED] Edit /etc/childwatch/childwatch.env (MTX_PATHS_CAM1_SOURCE and CHILDWATCH_PUBLIC_URL)."
fi
if [[ ! -f /etc/childwatch/ntfy-server.yml ]]; then
  cp "${APP_DIR}/deploy/jetson/ntfy/server.yml" /etc/childwatch/ntfy-server.yml
  chown root:"${SERVICE_USER}" /etc/childwatch/ntfy-server.yml
  chmod 640 /etc/childwatch/ntfy-server.yml
fi

if [[ -x /usr/src/tensorrt/bin/trtexec ]] || command -v trtexec >/dev/null 2>&1; then
  sudo -u "${SERVICE_USER}" bash "${APP_DIR}/deploy/jetson/02_build_trt_engines.sh"
else
  echo "[WARN] trtexec not found on this host; skipping standalone TRT build."
fi

echo "=== [8/8] Installing systemd units (ntfy + mediamtx + safecam) ==="
install -m 0644 "${APP_DIR}/deploy/jetson/systemd/ntfy.service" /etc/systemd/system/ntfy.service
install -m 0644 "${APP_DIR}/deploy/jetson/systemd/mediamtx.service" /etc/systemd/system/mediamtx.service
install -m 0644 "${APP_DIR}/deploy/jetson/systemd/safecam.service" /etc/systemd/system/safecam.service
systemctl daemon-reload
systemctl enable ntfy.service mediamtx.service safecam.service

echo ""
echo "[DONE] Jetson Orin Nano Super installation complete!"
echo "Next steps:"
echo "  1. Edit /etc/childwatch/childwatch.env (set MTX_PATHS_CAM1_SOURCE and your Jetson LAN IP in CHILDWATCH_PUBLIC_URL)."
echo "  2. Edit /etc/childwatch/ntfy-server.yml (set base-url to https://<jetson-lan-ip>:8443)."
echo "  3. Set Jetson to 25W/Super + headless multi-user.target:"
echo "       sudo nvpmodel -m 2 && sudo jetson_clocks"
echo "       sudo systemctl set-default multi-user.target"
echo "  4. Start all 3 services & run live field verification:"
echo "       sudo systemctl restart ntfy.service mediamtx.service safecam.service"
echo "       sudo bash ${APP_DIR}/deploy/jetson/verify_jetson_live.sh"
