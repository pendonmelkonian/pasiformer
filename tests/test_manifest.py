"""Integrity manifest."""

from __future__ import annotations

import json

from pasiformer.audit.manifest import build_manifest, verify_manifest, write_manifest


def test_manifest_excludes_itself(tmp_path) -> None:
    (tmp_path / "a.txt").write_text("alpha", encoding="utf-8")
    write_manifest(tmp_path)
    payload = json.loads((tmp_path / "integrity_manifest.json").read_text(encoding="utf-8"))
    assert [entry["path"] for entry in payload["files"]] == ["a.txt"]
    assert payload["file_count"] == 1


def test_manifest_detects_changes(tmp_path) -> None:
    (tmp_path / "a.txt").write_text("alpha", encoding="utf-8")
    write_manifest(tmp_path)
    (tmp_path / "a.txt").write_text("beta", encoding="utf-8")
    report = verify_manifest(tmp_path)
    assert report["changed"] == ["a.txt"]


def test_manifest_detects_deletions(tmp_path) -> None:
    (tmp_path / "a.txt").write_text("alpha", encoding="utf-8")
    write_manifest(tmp_path)
    (tmp_path / "a.txt").unlink()
    report = verify_manifest(tmp_path)
    assert report["missing"] == ["a.txt"]


def test_manifest_ignores_caches(tmp_path) -> None:
    (tmp_path / "a.txt").write_text("alpha", encoding="utf-8")
    cache = tmp_path / "__pycache__"
    cache.mkdir()
    (cache / "x.pyc").write_text("cache", encoding="utf-8")
    payload = build_manifest(tmp_path)
    assert [entry["path"] for entry in payload["files"]] == ["a.txt"]
