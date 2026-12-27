"""Privacy-safe async outbound alert notifier for PC & Mobile delivery.

Supports three optional push channels configured strictly via environment variables
(zero hardcoded secrets):
  1. Telegram Bot API (CHILDWATCH_TELEGRAM_BOT_TOKEN + CHILDWATCH_TELEGRAM_CHAT_ID)
     -> Instant push + already-blurred keyframe (<150 KB) to phone & PC.
  2. ntfy Push (CHILDWATCH_NTFY_URL + optional CHILDWATCH_NTFY_TOKEN)
     -> Works 100% On-Premise on school LAN (self-hosted ntfy) or cloud ntfy app.
  3. Generic Webhook JSON (CHILDWATCH_WEBHOOK_URL + optional CHILDWATCH_WEBHOOK_SECRET)
     -> Connects to custom school mobile apps, FCM/APNs bridge, Zalo OA relay, etc.

Privacy & Security Guardrails (Full Config A):
  - Never blocks the AI inference loop (all dispatches run in daemon threads).
  - Only sends already-blurred keyframes (never raw unblurred video/frames).
  - Uses neutral Vietnamese messages ("Cần xác minh"), 0% internal AI jargon.
  - Strict URL scheme validation + cloud metadata IP SSRF blocking.
  - Never returns secret tokens or raw credential URLs in status responses or logs.
"""

from __future__ import annotations

import hashlib
import hmac
import ipaddress
import json
import os
import threading
import urllib.error
import urllib.parse
import urllib.request
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from backend.app.core.models import EventRecord

ALLOWED_SCHEMES: frozenset[str] = frozenset({"http", "https"})
BLOCKED_HOSTS: frozenset[str] = frozenset(
    {
        "169.254.169.254",
        "metadata.google.internal",
        "metadata.goog",
    }
)
HTTP_TIMEOUT_SEC = 6.0


def validate_outbound_url(raw_url: str) -> str:
    """Validate an outbound notification URL (allowlist schemes + block metadata SSRF)."""
    url = raw_url.strip()
    if not url or len(url) > 1024:
        raise ValueError("Outbound URL is empty or exceeds maximum length.")
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme.lower() not in ALLOWED_SCHEMES:
        raise ValueError("Outbound URL must use http:// or https://.")
    host = (parsed.hostname or "").strip().lower()
    if not host:
        raise ValueError("Outbound URL must include a valid hostname.")
    if host in BLOCKED_HOSTS:
        raise ValueError("Outbound URL host is blocked for security.")
    try:
        ip_obj = ipaddress.ip_address(host)
        if ip_obj.is_link_local or ip_obj.is_multicast or ip_obj.is_unspecified:
            raise ValueError("Outbound URL IP range is blocked for security.")
    except ValueError as exc:
        if "blocked" in str(exc):
            raise
    return url


def _format_level_vi(level: str) -> str:
    if level == "RED_CONFIRMED":
        return "Cần xác minh ngay"
    if level == "YELLOW_REVIEW":
        return "Cần chú ý"
    return "Thông báo giám sát"


def _format_kind_vi(kind: str) -> str:
    mapping = {
        "fight": "Xô xát / ẩu đả",
        "bullying_corner": "Dồn góc / bắt nạt",
        "fall": "Té ngã cần hỗ trợ",
        "tamper": "Bất thường tín hiệu camera",
    }
    return mapping.get(kind, "Cần kiểm tra")


def _encode_multipart_form(
    fields: dict[str, str],
    file_field: str,
    filename: str,
    file_bytes: bytes,
    content_type: str = "image/jpeg",
) -> tuple[bytes, str]:
    boundary = f"----ChildWatchBoundary{uuid.uuid4().hex}"
    chunks: list[bytes] = []
    for k, v in fields.items():
        chunks.append(f"--{boundary}\r\n".encode("utf-8"))
        chunks.append(f'Content-Disposition: form-data; name="{k}"\r\n\r\n'.encode("utf-8"))
        chunks.append(v.encode("utf-8"))
        chunks.append(b"\r\n")
    chunks.append(f"--{boundary}\r\n".encode("utf-8"))
    chunks.append(
        f'Content-Disposition: form-data; name="{file_field}"; filename="{filename}"\r\n'.encode("utf-8")
    )
    chunks.append(f"Content-Type: {content_type}\r\n\r\n".encode("utf-8"))
    chunks.append(file_bytes)
    chunks.append(f"\r\n--{boundary}--\r\n".encode("utf-8"))
    return b"".join(chunks), f"multipart/form-data; boundary={boundary}"


@dataclass(frozen=True, slots=True)
class NotificationDeliveryResult:
    channel: str
    ok: bool
    detail: str


class AlertNotifier:
    """Async multi-channel push dispatcher driven strictly by environment variables."""

    def __init__(self, env: dict[str, str] | None = None) -> None:
        self._env = env if env is not None else os.environ

    def _get(self, key: str) -> str:
        return str(self._env.get(key, "")).strip()

    @property
    def telegram_enabled(self) -> bool:
        return bool(self._get("CHILDWATCH_TELEGRAM_BOT_TOKEN") and self._get("CHILDWATCH_TELEGRAM_CHAT_ID"))

    @property
    def ntfy_enabled(self) -> bool:
        raw = self._get("CHILDWATCH_NTFY_URL")
        if not raw:
            return False
        try:
            validate_outbound_url(raw)
            return True
        except ValueError:
            return False

    @property
    def webhook_enabled(self) -> bool:
        raw = self._get("CHILDWATCH_WEBHOOK_URL")
        if not raw:
            return False
        try:
            validate_outbound_url(raw)
            return True
        except ValueError:
            return False

    def _public_base_url(self) -> str | None:
        base = self._get("CHILDWATCH_PUBLIC_URL").rstrip("/")
        if not base:
            return None
        try:
            validate_outbound_url(base)
            return base
        except ValueError:
            return None

    def _public_events_url(self) -> str | None:
        base = self._public_base_url()
        return f"{base}/events/" if base else None

    def get_status(self) -> dict[str, Any]:
        """Return safe boolean channel status (NEVER leaks tokens or private URLs)."""
        channels = {
            "telegram": self.telegram_enabled,
            "ntfy": self.ntfy_enabled,
            "webhook": self.webhook_enabled,
        }
        return {
            "channels": channels,
            "enabled_count": sum(1 for v in channels.values() if v),
            "public_url_configured": self._public_events_url() is not None,
            "privacy_mode": "blurred_keyframe_only",
        }

    def notify_event_async(self, event: EventRecord, blurred_keyframe_path: Path | None = None) -> None:
        """Fire-and-forget dispatch so AI inference is never delayed by network I/O."""
        if not (self.telegram_enabled or self.ntfy_enabled or self.webhook_enabled):
            return
        threading.Thread(
            target=self._dispatch_event,
            args=(event, blurred_keyframe_path),
            name=f"notify-{event.event_id}",
            daemon=True,
        ).start()

    def _build_neutral_message(self, event: EventRecord) -> str:
        title = _format_level_vi(event.level)
        kind = _format_kind_vi(event.event_kind)
        lines = [
            f"[ChildWatch] {title}",
            f"Tình huống: {kind}",
            event.message,
            f"Thời gian (UTC): {event.timestamps.onset_utc}",
        ]
        link = self._public_events_url()
        if link:
            lines.append(f"Xem & xác minh: {link}")
        return "\n".join(lines)

    def _send_telegram(self, text: str, blurred_keyframe_path: Path | None = None) -> NotificationDeliveryResult:
        token = self._get("CHILDWATCH_TELEGRAM_BOT_TOKEN")
        chat_id = self._get("CHILDWATCH_TELEGRAM_CHAT_ID")
        if not token or not chat_id:
            return NotificationDeliveryResult("telegram", False, "Chưa cấu hình Telegram.")

        try:
            if blurred_keyframe_path is not None and blurred_keyframe_path.is_file():
                img_bytes = blurred_keyframe_path.read_bytes()
                if 0 < len(img_bytes) <= 250_000:
                    body, ctype = _encode_multipart_form(
                        fields={"chat_id": chat_id, "caption": text[:900]},
                        file_field="photo",
                        filename="event_blurred.jpg",
                        file_bytes=img_bytes,
                    )
                    url = f"https://api.telegram.org/bot{token}/sendPhoto"
                    req = urllib.request.Request(
                        url,
                        data=body,
                        headers={"Content-Type": ctype},
                        method="POST",
                    )
                    with urllib.request.urlopen(req, timeout=HTTP_TIMEOUT_SEC) as resp:
                        if 200 <= resp.status < 300:
                            return NotificationDeliveryResult("telegram", True, "Đã gửi ảnh mờ mặt qua Telegram.")

            payload = json.dumps({"chat_id": chat_id, "text": text[:3500]}).encode("utf-8")
            url = f"https://api.telegram.org/bot{token}/sendMessage"
            req = urllib.request.Request(
                url,
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=HTTP_TIMEOUT_SEC) as resp:
                if 200 <= resp.status < 300:
                    return NotificationDeliveryResult("telegram", True, "Đã gửi thông báo qua Telegram.")
                return NotificationDeliveryResult("telegram", False, f"Telegram trả mã HTTP {resp.status}.")
        except urllib.error.HTTPError as exc:
            return NotificationDeliveryResult("telegram", False, f"Telegram từ chối yêu cầu (HTTP {exc.code}).")
        except Exception:
            return NotificationDeliveryResult("telegram", False, "Không kết nối được tới Telegram.")

    def _build_ntfy_headers(
        self,
        title: str,
        urgent: bool = False,
        event: EventRecord | None = None,
    ) -> dict[str, str]:
        """Build RFC-safe ASCII headers for LAN/Cloud ntfy push (with blurred keyframe Attach)."""
        headers: dict[str, str] = {
            "Title": title.encode("ascii", errors="ignore").decode("ascii") or "ChildWatch Alert",
            "Priority": "high" if urgent else "default",
            "Tags": "rotating_light" if urgent else "bell",
            "Content-Type": "text/plain; charset=utf-8",
        }
        base_url = self._public_base_url()
        events_url = self._public_events_url()
        if events_url:
            headers["Click"] = events_url
            headers["Actions"] = f"view, Xem su kien, {events_url}"
        # On 100% LAN ntfy, attach the already-blurred keyframe URL so Android/iOS shows it on lock screen.
        if (
            event is not None
            and base_url
            and not self._get("CHILDWATCH_AUTH_TOKEN")
            and event.privacy.keyframes
        ):
            kf0 = event.privacy.keyframes[0]
            if kf0.startswith("/api/v1/events/"):
                headers["Attach"] = f"{base_url}{kf0}"
                headers["Filename"] = f"{event.event_id}_blurred.jpg"
        token = self._get("CHILDWATCH_NTFY_TOKEN")
        if token:
            headers["Authorization"] = f"Bearer {token}"
        return headers

    def _send_ntfy(
        self,
        title: str,
        text: str,
        urgent: bool = False,
        event: EventRecord | None = None,
    ) -> NotificationDeliveryResult:
        raw_url = self._get("CHILDWATCH_NTFY_URL")
        if not raw_url:
            return NotificationDeliveryResult("ntfy", False, "Chưa cấu hình ntfy.")
        try:
            url = validate_outbound_url(raw_url)
            headers = self._build_ntfy_headers(title=title, urgent=urgent, event=event)
            req = urllib.request.Request(
                url,
                data=text.encode("utf-8"),
                headers=headers,
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=HTTP_TIMEOUT_SEC) as resp:
                if 200 <= resp.status < 300:
                    return NotificationDeliveryResult("ntfy", True, "Đã đẩy thông báo ntfy thành công.")
                return NotificationDeliveryResult("ntfy", False, f"ntfy trả mã HTTP {resp.status}.")
        except ValueError as exc:
            return NotificationDeliveryResult("ntfy", False, str(exc))
        except urllib.error.HTTPError as exc:
            return NotificationDeliveryResult("ntfy", False, f"ntfy từ chối yêu cầu (HTTP {exc.code}).")
        except Exception:
            return NotificationDeliveryResult("ntfy", False, "Không kết nối được tới máy chủ ntfy.")

    def _send_webhook(self, payload_obj: dict[str, Any]) -> NotificationDeliveryResult:
        raw_url = self._get("CHILDWATCH_WEBHOOK_URL")
        if not raw_url:
            return NotificationDeliveryResult("webhook", False, "Chưa cấu hình Webhook.")
        try:
            url = validate_outbound_url(raw_url)
            body = json.dumps(payload_obj, ensure_ascii=False).encode("utf-8")
            headers: dict[str, str] = {
                "Content-Type": "application/json; charset=utf-8",
                "User-Agent": "ChildWatch-Edge/2.0",
            }
            secret = self._get("CHILDWATCH_WEBHOOK_SECRET")
            if secret:
                sig = hmac.new(secret.encode("utf-8"), body, hashlib.sha256).hexdigest()
                headers["X-ChildWatch-Signature"] = f"sha256={sig}"
            req = urllib.request.Request(url, data=body, headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=HTTP_TIMEOUT_SEC) as resp:
                if 200 <= resp.status < 300:
                    return NotificationDeliveryResult("webhook", True, "Đã gửi Webhook thành công.")
                return NotificationDeliveryResult("webhook", False, f"Webhook trả mã HTTP {resp.status}.")
        except ValueError as exc:
            return NotificationDeliveryResult("webhook", False, str(exc))
        except urllib.error.HTTPError as exc:
            return NotificationDeliveryResult("webhook", False, f"Webhook trả lỗi HTTP {exc.code}.")
        except Exception:
            return NotificationDeliveryResult("webhook", False, "Không kết nối được tới địa chỉ Webhook.")

    def _dispatch_event(self, event: EventRecord, blurred_keyframe_path: Path | None) -> list[NotificationDeliveryResult]:
        results: list[NotificationDeliveryResult] = []
        text = self._build_neutral_message(event)
        urgent = event.level == "RED_CONFIRMED"
        if self.telegram_enabled:
            results.append(self._send_telegram(text, blurred_keyframe_path=blurred_keyframe_path))
        if self.ntfy_enabled:
            ntfy_title = (
                "ChildWatch - Can kiem tra camera"
                if event.event_kind == "tamper"
                else "ChildWatch - Can xac minh"
            )
            results.append(self._send_ntfy(ntfy_title, text, urgent=urgent, event=event))
        if self.webhook_enabled:
            payload = {
                "type": "childwatch.alert",
                "event_id": event.event_id,
                "device_id": event.device_id,
                "camera_id": event.camera_id,
                "level_label": _format_level_vi(event.level),
                "kind_label": _format_kind_vi(event.event_kind),
                "message": event.message,
                "onset_utc": event.timestamps.onset_utc,
                "review_url": self._public_events_url(),
                "privacy_blurred": True,
            }
            results.append(self._send_webhook(payload))
        return results

    def send_test(self) -> dict[str, Any]:
        """Send a safe neutral test notification to all configured channels."""
        now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        text = f"[ChildWatch] Kiểm tra kết nối thông báo thiết bị ({now_iso}). Hệ thống hoạt động bình thường."
        results: list[NotificationDeliveryResult] = []
        if self.telegram_enabled:
            results.append(self._send_telegram(text, blurred_keyframe_path=None))
        if self.ntfy_enabled:
            results.append(self._send_ntfy("ChildWatch Test", text, urgent=False))
        if self.webhook_enabled:
            results.append(
                self._send_webhook(
                    {
                        "type": "childwatch.test",
                        "message": text,
                        "sent_utc": now_iso,
                        "privacy_blurred": True,
                    }
                )
            )
        return {
            "sent_count": len(results),
            "results": [
                {"channel": r.channel, "ok": r.ok, "detail": r.detail} for r in results
            ],
        }
