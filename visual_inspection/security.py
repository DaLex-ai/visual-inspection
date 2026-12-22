"""Bound untrusted HTTP requests before multipart parsing."""

import asyncio
import base64
import hashlib
import hmac
from time import monotonic

from starlette.responses import JSONResponse

from .config import MAX_BATCH, MAX_IMAGE_BYTES

PUBLIC = {"/healthz", "/api/v1/health", "/api/v1/version"}
OPERATOR = {"/metrics", "/health", "/v1/models", "/docs", "/redoc", "/openapi.json"}
UPLOAD = {"/v1/inspections", "/v1/batches"}


class SecurityMiddleware:
    def __init__(self, app, settings, store):
        self.app = app
        self.settings = settings
        self.users = settings.credentials
        self.store = store
        self.windows = {}
        self.uploads = 0

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)

        headers = dict(scope.get("headers", []))
        path = scope["path"]
        owner = "__local__"

        async def secure_send(message):
            if message["type"] == "http.response.start":
                message.setdefault("headers", []).extend(
                    [
                        (b"x-content-type-options", b"nosniff"),
                        (b"x-frame-options", b"DENY"),
                        (b"referrer-policy", b"no-referrer"),
                        (b"cache-control", b"no-store"),
                    ]
                )
            await send(message)

        async def reject(status, detail, extra=None):
            await JSONResponse({"detail": detail}, status_code=status, headers=extra)(
                scope, receive, secure_send
            )

        if self.users and path not in PUBLIC:
            try:
                scheme, encoded = headers.get(b"authorization", b"").split(b" ", 1)
                if scheme.lower() != b"basic":
                    raise ValueError
                owner, token = base64.b64decode(encoded, validate=True).decode().split(":", 1)
            except (ValueError, UnicodeError):
                return await reject(
                    401, "Authentication required", {"WWW-Authenticate": 'Basic realm="Visual Inspection"'}
                )
            actual = hashlib.sha256(token.encode()).hexdigest()
            from .backend import DATABASE_ERRORS

            try:
                account = await self.store.credential(owner)
            except DATABASE_ERRORS:
                return await reject(503, "Authentication unavailable")
            expected = account["digest"] if account else "0" * 64
            if not hmac.compare_digest(actual, expected) or not account or account["revoked"]:
                return await reject(
                    401, "Authentication required", {"WWW-Authenticate": 'Basic realm="Visual Inspection"'}
                )
            if path in OPERATOR and not account["operator"]:
                return await reject(403, "Operator access required")

        scope.setdefault("state", {})["owner"] = owner
        if path not in PUBLIC and self.settings.requests_per_minute:
            now = monotonic()
            start, count = self.windows.get(owner, (now, 0))
            if now - start >= 60:
                start, count = now, 0
            if count >= self.settings.requests_per_minute:
                return await reject(
                    429, "Rate limit exceeded", {"Retry-After": str(max(1, int(60 - (now - start))))}
                )
            self.windows[owner] = start, count + 1

        feedback = (
            scope["method"] == "PUT" and path.startswith("/v1/inspections/") and path.endswith("/feedback")
        )
        if (scope["method"] == "POST" and path in UPLOAD) or feedback:
            origin = headers.get(b"origin")
            expected_origin = scope["scheme"].encode() + b"://" + headers.get(b"host", b"")
            if origin is not None and origin != expected_origin:
                return await reject(403, "Cross-origin upload denied")
            limit = (
                16 * 1024
                if feedback
                else (MAX_BATCH if path.endswith("/batches") else 1) * MAX_IMAGE_BYTES + 128 * 1024
            )
            length = headers.get(b"content-length", b"")
            if length and (not length.isdigit() or len(length) > 20):
                return await reject(400, "Invalid Content-Length")
            if length and int(length) > limit:
                return await reject(413, "Upload exceeds the request limit")
            if self.uploads >= self.settings.upload_slots:
                return await reject(429, "Too many concurrent uploads", {"Retry-After": "2"})
            self.uploads += 1
            try:
                body = bytearray()
                try:
                    async with asyncio.timeout(self.settings.upload_timeout):
                        while True:
                            message = await receive()
                            if message["type"] == "http.disconnect":
                                return
                            body.extend(message.get("body", b""))
                            if len(body) > limit:
                                return await reject(413, "Upload exceeds the request limit")
                            if not message.get("more_body", False):
                                break
                except TimeoutError:
                    return await reject(408, "Upload timed out")
                if length and int(length) != len(body):
                    return await reject(400, "Content-Length mismatch")
                original_receive = receive
                delivered = False

                async def replay():
                    nonlocal delivered
                    if delivered:
                        return await original_receive()
                    delivered = True
                    return {"type": "http.request", "body": bytes(body), "more_body": False}

                return await self.app(scope, replay, secure_send)
            finally:
                self.uploads -= 1

        return await self.app(scope, receive, secure_send)
