"""Streamable HTTP through the same application that serves the Mira dashboard."""

import asyncio
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock

import httpx
import pytest

from mira.dashboard import api
from mira.dashboard.db import AppDatabase
from mira.platforms.server import create_app

pytest.importorskip("mcp")
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client


@pytest.fixture
def db(tmp_path, monkeypatch):
    monkeypatch.setenv("MIRA_INDEX_DIR", str(tmp_path))
    monkeypatch.setenv("MIRA_UI_DIST", str(tmp_path))
    (tmp_path / "index.html").write_text("Mira SPA")
    monkeypatch.delenv("DATABASE_URL", raising=False)
    db = AppDatabase(url="", admin_password="admin")
    db.register_repo("acme", "web")
    monkeypatch.setattr(api, "_app_db", db)
    monkeypatch.setattr("mira.security.poller.run_forever", AsyncMock())
    return db


def client(app, token=None):
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="https://mira.example",
        headers={"Authorization": f"Bearer {token}"} if token else {},
    )


@asynccontextmanager
async def connect(app, token):
    async with (
        client(app, token) as http,
        streamable_http_client("https://mira.example/mcp", http_client=http) as (read, write, _),
        ClientSession(read, write) as session,
    ):
        await session.initialize()
        yield session


async def test_http_disabled_by_default(db):
    async with client(create_app()) as http:
        assert (await http.get("/mcp")).status_code == 404
        assert (await http.post("/mcp")).status_code == 405  # Only the GET-only SPA route matches.
        assert (await http.get("/")).text == "Mira SPA"


async def test_http_session_and_origin(db):
    app = create_app(mcp_mode="read-only")
    async with app.router.lifespan_context(app), client(app) as http:
        assert (await http.get("/health")).status_code == 200
        await http.post("/api/auth/login", json={"username": "admin", "password": "admin"})
        token = http.cookies["mira_session"]
        assert (await http.post("/mcp")).status_code == 401
        assert (
            await http.post("/mcp", headers={"Authorization": "Bearer invalid"})
        ).status_code == 401
        headers = {"Authorization": f"Bearer {token}", "Origin": "https://other.example"}
        assert (await http.post("/mcp", headers=headers)).status_code == 403
        async with connect(app, token) as session:
            tools = (await session.list_tools()).tools
            assert tools and all(t.annotations.readOnlyHint for t in tools)
            result = await session.call_tool("list_repositories")
            assert result.structuredContent["result"][0]["repo"] == "web"
        await http.post("/api/auth/logout")
        headers.pop("Origin")
        assert (await http.post("/mcp", headers=headers)).status_code == 401


async def test_http_users_keep_their_own_permissions(db):
    app = create_app(mcp_mode="read-write")
    viewer = db.create_session(db.create_user("viewer", "password").id)
    admin = db.create_session(db.authenticate("admin", "admin").id)

    async def change(token, value):
        async with connect(app, token) as session:
            return await session.call_tool(
                "update_settings",
                {
                    "section": "filter",
                    "changes": {"max_comments": value},
                },
            )

    async with app.router.lifespan_context(app):
        denied, allowed = await asyncio.gather(change(viewer, 3), change(admin, 7))
        assert denied.isError and "403" in denied.content[0].text
        assert not allowed.isError
        assert db.get_global_review_overrides() == {"filter": {"max_comments": 7}}
