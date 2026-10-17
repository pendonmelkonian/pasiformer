"""SHA-256 manifest of the shipped tree."""

from __future__ import annotations

import hashlib
from pathlib import Path

from pasiformer.shared.io import write_json

EXCLUDED_DIRECTORIES = {
    ".git",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "runs",
    "outputs",
    ".venv",
    "venv",
    "build",
    "dist",
}
EXCLUDED_SUFFIXES = {".pyc", ".pyo", ".tmp"}
MANIFEST_NAME = "integrity_manifest.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def iter_files(root: Path) -> list[Path]:
    files: list[Path] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(root)
        if any(
            part in EXCLUDED_DIRECTORIES or part.endswith(".egg-info") for part in relative.parts
        ):
            continue
        if path.suffix in EXCLUDED_SUFFIXES:
            continue
        if relative.as_posix() == MANIFEST_NAME:
            continue
        files.append(path)
    return files


def build_manifest(root: str | Path, package: str = "pasiformer") -> dict[str, object]:
    base = Path(root)
    entries = [
        {
            "path": path.relative_to(base).as_posix(),
            "size": path.stat().st_size,
            "sha256": sha256(path),
        }
        for path in iter_files(base)
    ]
    return {
        "schema": 1,
        "package": package,
        "algorithm": "sha256",
        "file_count": len(entries),
        "files": entries,
    }


def write_manifest(root: str | Path, package: str = "pasiformer") -> Path:
    payload = build_manifest(root, package)
    return write_json(Path(root) / MANIFEST_NAME, payload)


def verify_manifest(root: str | Path) -> dict[str, object]:
    base = Path(root)
    manifest_path = base / MANIFEST_NAME
    if not manifest_path.is_file():
        raise FileNotFoundError("manifest is missing")
    import json

    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    missing: list[str] = []
    changed: list[str] = []
    for entry in payload["files"]:
        target = base / entry["path"]
        if not target.is_file():
            missing.append(entry["path"])
            continue
        if sha256(target) != entry["sha256"]:
            changed.append(entry["path"])
    return {
        "missing": sorted(missing),
        "changed": sorted(changed),
        "file_count": payload["file_count"],
    }
