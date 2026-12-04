from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from starlette.applications import Starlette
from starlette.responses import Response
from starlette.routing import Route
from starlette.testclient import TestClient

from web import buckets


@pytest.fixture
def gallery(tmp_path, monkeypatch):
    media = tmp_path / "_media"
    directory = media / "one"
    directory.mkdir(parents=True)
    (directory / "a.jpg").write_bytes(b"first")
    (directory / "b.png").write_bytes(b"second")
    meta = {"media": [
        {"path": "_media/one/a.jpg", "stored": True},
        {"path": "_media/one/audio.ogg", "stored": True},
        {"path": "_media/one/b.png", "stored": True, "title": "第二张"},
    ]}
    row = {"id": "one", "metadata": meta, "content": "正文"}
    manager = SimpleNamespace(
        get=AsyncMock(return_value=row), get_triggered_feels=AsyncMock(return_value=[]),
        media_store=SimpleNamespace(vault_dir=tmp_path, media_dir=media),
    )
    sh = buckets.sh
    monkeypatch.setattr(sh, "bucket_mgr", manager)
    monkeypatch.setattr(sh, "decay_engine", SimpleNamespace(calculate_score=lambda _: 0))
    monkeypatch.setattr(sh, "deletion_requests", None)
    monkeypatch.setattr(sh, "_require_auth", lambda req: None if req.headers.get("x-test") else Response(status_code=401))
    routes = []
    def register(path, methods):
        def add(fn):
            routes.append(Route(path, fn, methods=methods))
            return fn
        return add
    buckets.register(SimpleNamespace(custom_route=register))
    with TestClient(Starlette(routes=routes)) as client:
        yield client, meta, manager


def test_detail_and_photos_follow_attachment_order(gallery):
    client, meta, _ = gallery
    client.headers["x-test"] = "yes"
    assert client.get("/api/bucket/one").json()["photos"] == ["", "第二张"]
    first = client.get("/api/bucket/one/photos/0")
    assert first.content == b"first"
    assert first.headers["content-type"] == "image/jpeg"
    assert "no-store" in first.headers["cache-control"]
    assert client.get("/api/bucket/one/photos/1").content == b"second"
    assert client.get("/api/bucket/one/photos/2").status_code == 404
    meta.clear()
    assert client.get("/api/bucket/one").json()["photos"] == []


def test_photo_respects_dashboard_and_letter_access(gallery):
    client, meta, manager = gallery
    url = "/api/bucket/one/photos/0"
    assert client.get(url).status_code == 401
    manager.get.assert_not_called()
    client.headers["x-test"] = "yes"
    meta.update(type="letter", lock_type="permanent", locked_by="ai")
    assert client.get(url).status_code == 404
    manager.get.return_value = None
    assert client.get(url).status_code == 404


def test_missing_or_unrelated_files_are_not_served(gallery, tmp_path):
    client, meta, _ = gallery
    client.headers["x-test"] = "yes"
    (tmp_path / "other.jpg").write_bytes(b"unrelated")
    for path in ["other.jpg", "_media/one/missing.jpg", "_media/one/a.svg"]:
        meta["media"] = [{"path": path, "stored": True}]
        assert client.get("/api/bucket/one/photos/0").status_code == 404


def test_legacy_attachments_do_not_shift_photo_numbers(gallery):
    client, meta, _ = gallery
    client.headers["x-test"] = "yes"
    meta["media"].insert(0, {"path": "legacy.jpg", "title": "Legacy reference"})
    meta["media"].insert(1, {"path": "note.txt", "stored": True})
    assert client.get("/api/bucket/one").json()["photos"] == ["", "第二张"]
    assert client.get("/api/bucket/one/photos/0").content == b"first"
    assert client.get("/api/bucket/one/photos/1").content == b"second"
