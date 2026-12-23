"""Authenticated Streamable HTTP endpoint for the main Mira app."""

from __future__ import annotations

import httpx
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from mira.dashboard import api
from mira.dashboard.auth import SESSION_COOKIE
from mira.mcp_server import create_server


class MCPHttp:
    def __init__(self, dashboard: ASGIApp, *, allow_writes: bool) -> None:
        self.dashboard = dashboard
        self.server = create_server(allow_writes=allow_writes)
        self.app = self.server.streamable_http_app()

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        request = Request(scope)
        # Native MCP clients normally omit Origin. Reject cross-origin browsers
        # and never let a browser's ambient dashboard cookie authorize MCP.
        origin = request.headers.get("origin")
        if origin is not None and origin != f"{request.url.scheme}://{request.url.netloc}":
            await JSONResponse({"error": "Invalid origin"}, status_code=403)(scope, receive, send)
            return
        scheme, _, token = request.headers.get("authorization", "").partition(" ")
        # Match AuthMiddleware. Parallel worker threads cannot safely reuse
        # the same SQLite session lookup on the shared dashboard connection.
        if scheme.lower() != "bearer" or not token or not api._app_db.validate_session(token):
            await JSONResponse(
                {"error": "A valid Mira session is required"},
                status_code=401,
                headers={"WWW-Authenticate": "Bearer"},
            )(scope, receive, send)
            return

        # Route through the same auth middleware and permissions as dashboard
        # requests, without a network round trip or a shared cookie jar.
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=self.dashboard, raise_app_exceptions=False),
            base_url="http://mira",
            cookies={SESSION_COOKIE: token},
        ) as client:
            request.state.mira_client = client
            await self.app(scope, receive, send)
