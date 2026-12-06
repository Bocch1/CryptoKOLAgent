"""Capture and verify immutable inputs shared by replay attempts."""

import json
import re
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory


MANIFEST = "input-snapshot.json"


def _identity(path: Path) -> tuple[int, ...] | None:
    try:
        info = path.stat()
    except FileNotFoundError:
        return None
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def capture_inputs(root: Path, source: Path, filenames: tuple[str, ...]) -> str:
    root.mkdir(parents=True, exist_ok=True)
    before = {name: _identity(source / name) for name in filenames}
    with TemporaryDirectory(dir=root) as temporary:
        staged = Path(temporary) / "snapshot"
        staged.mkdir()
        digests = {}
        for name, identity in before.items():
            digests[name] = None
            if identity is not None:
                content = (source / name).read_bytes()
                (staged / name).write_bytes(content)
                digests[name] = sha256(content).hexdigest()
        if before != {name: _identity(source / name) for name in filenames}:
            raise ValueError("Replay inputs changed while the snapshot was being captured")
        manifest = json.dumps(digests, sort_keys=True).encode("utf-8")
        key = sha256(manifest).hexdigest()
        (staged / MANIFEST).write_bytes(manifest)
        destination = root / key
        try:
            staged.rename(destination)
        except OSError:
            if not destination.is_dir():
                raise
    return key


def verify_inputs(root: Path, key: str, filenames: tuple[str, ...]) -> Path:
    if not re.fullmatch(r"[0-9a-f]{64}", key):
        raise ValueError("Invalid replay snapshot identifier")
    directory = root / key
    manifest = (directory / MANIFEST).read_bytes()
    if sha256(manifest).hexdigest() != key:
        raise ValueError("Replay snapshot manifest digest mismatch")
    digests = json.loads(manifest)
    if set(digests) != set(filenames):
        raise ValueError("Replay snapshot has unexpected inputs")
    for name in filenames:
        path = directory / name
        expected = digests[name]
        actual = sha256(path.read_bytes()).hexdigest() if path.exists() else None
        if actual != expected:
            raise ValueError(f"Replay snapshot digest mismatch for {name}")
    return directory
