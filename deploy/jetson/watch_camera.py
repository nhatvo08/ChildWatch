"""Run from another LAN host using the school CA. No media or credentials retrieved."""

import argparse
import json
import time
import urllib.request
from datetime import datetime, timezone
from urllib.parse import urlsplit


def healthy(url):
    if urlsplit(url).scheme != "https":
        raise ValueError("Trusted HTTPS endpoint required")
    try:
        with urllib.request.urlopen(url.rstrip("/") + "/health", timeout=5) as response:
            status = json.load(response)
        last = datetime.fromisoformat(status["last_frame_utc"].replace("Z", "+00:00"))
        age = (datetime.now(timezone.utc) - last).total_seconds()
        return status["camera_ok"] and 0 <= age < 30
    except (KeyError, TypeError, OSError, ValueError, AttributeError):
        return False


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("url")
    args = parser.parse_args()
    missed = 0
    while True:
        start = time.monotonic()
        if healthy(args.url):
            if missed >= 3:
                print("RECOVERED", flush=True)
            missed = 0
        else:
            missed += 1
            if missed in (3, 6):
                print("ALERT camera or host unavailable", missed, "failed samples", flush=True)
        time.sleep(max(0, 10 - (time.monotonic() - start)))
