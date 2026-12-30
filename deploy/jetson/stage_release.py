"""Verify a signed release and unpack to a NEW staging directory only."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tarfile


def policy(meta, current, rollback):
    if meta.get("target") != "orin-nano-8gb-1cam" or not isinstance(meta.get("version"), int):
        raise ValueError("Incompatible target")
    if rollback:
        if meta["version"] >= current or meta.get("authorized_rollback_from") != current:
            raise ValueError("Rollback not approved for this version")
    elif meta["version"] <= current:
        raise ValueError("Replayed release or downgrade")
    if meta.get("licenses_approved") is not True or not meta.get("inventory"):
        raise ValueError("Incomplete license review")
    if not (0 <= meta.get("max_unresolved_cvss", 10) < 7):
        raise ValueError("Missing scan or unresolved high severity issue")


def stage(root, key, current, destination, rollback=False):
    manifest = root / "release.json"
    subprocess.run(
        [
            "openssl",
            "dgst",
            "-sha256",
            "-verify",
            str(key),
            "-signature",
            str(root / "release.sig"),
            str(manifest),
        ],
        check=True,
    )
    meta = json.loads(manifest.read_bytes())
    policy(meta, current, rollback)
    archive = root / "childwatch_jetson_runtime.tar.gz"
    with archive.open("rb") as source:
        digest = hashlib.sha256()
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
        if digest.hexdigest() != meta["archive_sha256"]:
            raise ValueError("Wrong archive hash")
        source.seek(0)
        with tarfile.open(fileobj=source, mode="r:gz") as tf:
            members = tf.getmembers()
            if sum(m.size for m in members) > 2_000_000_000:
                raise ValueError("Bundle too large")
            if set(meta["inventory"]) != {m.name for m in members}:
                raise ValueError("Incomplete inventory")
            for m in members:
                parts = m.name.split("/")
                if (
                    not m.isfile()
                    or parts[0] != "childwatch-runtime"
                    or len(parts) < 2
                    or any(p in ("", ".", "..") for p in parts)
                    or "\\" in m.name
                    or ":" in m.name
                ):
                    raise ValueError("Unsafe member")
            destination.mkdir(exist_ok=False)
            for m in members:
                path = destination / m.name
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("xb") as output, tf.extractfile(m) as item:
                    shutil.copyfileobj(item, output)
    return meta["version"]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("release", type=Path)
    p.add_argument("destination", type=Path)
    p.add_argument("--rollback", action="store_true")
    args = p.parse_args()
    trusted = Path("/etc/childwatch")
    print(
        "Verified, pending manual activation:",
        stage(
            args.release,
            trusted / "release-public.pem",
            int((trusted / "version").read_text()),
            args.destination,
            args.rollback,
        ),
    )
