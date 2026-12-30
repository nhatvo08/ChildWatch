"""Resolve local ntfy topics without exposing addresses or credentials to clients."""
import ipaddress
import os
import re
from urllib.parse import urlsplit


def lan_url(url):
    try:
        u = urlsplit(url)
        addr = ipaddress.ip_address(u.hostname or "")
        return (
            u.scheme == "https" and u.username is None and not u.query and not u.fragment
            and u.port != 0 and not any(ch.isspace() for ch in url)
            and any(addr in ipaddress.ip_network(net) for net in (
                "10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "fc00::/7"
            ))
        )
    except ValueError:
        return False


def topic_url(recipient):
    key = {"desk": "URL", "board": "BOARD_URL", "tech": "TECH_URL"}.get(recipient)
    if recipient.startswith("user:"):
        key = "USER_" + recipient[5:]
    if not key:
        return ""
    url = os.getenv("CHILDWATCH_NTFY_" + key, "").strip().rstrip("/")
    if not lan_url(url) or not re.fullmatch(r"/[a-zA-Z0-9_-]{1,64}", urlsplit(url).path):
        return ""
    return url


def resolve_recipient(conn, requested):
    """Only the designated desk may replace an unavailable personal route."""
    if requested.startswith("user:"):
        eligible = conn.execute(
            "SELECT 1 FROM accounts WHERE username=? AND enabled AND camera_access AND role='operator'",
            (requested[5:],),
        ).fetchone()
        if not eligible or not topic_url(requested):
            return "desk"
    return requested


def destination(recipient):
    url = topic_url(recipient)
    if not url:
        return recipient
    parts = urlsplit(url)
    return (ipaddress.ip_address(parts.hostname), parts.port or 443, parts.path)
