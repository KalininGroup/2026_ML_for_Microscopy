"""Send a file so the browser can revalidate it: an ETag from size and modification time, and 304 Not Modified (no
body) when the browser already has that version. The Cache-Control header comes from the caller or the policy in
main.py."""
from __future__ import annotations

from pathlib import Path

from fastapi import Request
from fastapi.responses import FileResponse, Response


def send(request: Request, path: Path, headers: dict | None = None) -> Response:
    st = path.stat()
    etag = f'"{st.st_size:x}-{st.st_mtime_ns:x}"'
    h = {**(headers or {}), "ETag": etag}
    if etag in [t.strip() for t in request.headers.get("if-none-match", "").split(",")]:
        return Response(status_code=304, headers=h)
    return FileResponse(path, headers=h)
