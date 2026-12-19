"""The only way the tool reaches the internet: fixed hosts, polite pauses, retries, a cache, replay.

Keys are read from environment variables and removed from every URL or error before it is logged.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from .settings import ALLOWED_HOSTS, KEY_NAMES, USER_AGENT, Settings


class SourceError(Exception):
    """A source did not answer, refused, or answered with something we cannot use.

    ``status`` is the HTTP status code when the source refused with one (e.g. 429), else None."""

    def __init__(self, *args, status: int | None = None):
        super().__init__(*args)
        self.status = status


@dataclass
class Reply:
    body: bytes
    status: int
    source: str
    from_cache: bool
    credits_used: int = 0             # OpenAlex only, read from the answer's headers
    credits_left: int | None = None   # OpenAlex only


def load_env_file(path: str | os.PathLike | None = None) -> None:
    """Read KEY=value lines into the environment without overwriting what is already set.

    Looks at MH3_ENV_FILE first (a file outside the repo), then ./.env (ignored by git). Never prints values.
    """
    for candidate in [path, os.environ.get("MH3_ENV_FILE"), ".env"]:
        if candidate and os.path.isfile(candidate):
            for line in open(candidate, encoding="utf-8"):
                key, sep, value = line.strip().partition("=")
                key = key.strip()
                if sep and key and not key.startswith("#") and value.strip():
                    os.environ.setdefault(key, value.strip().strip('"').strip("'"))


def keys() -> dict[str, str]:
    return {k: os.environ[k].strip() for k in KEY_NAMES if os.environ.get(k, "").strip()}


def scrub(text: str) -> str:
    """Remove every key value from a string (URLs, error messages)."""
    for value in keys().values():
        if value:
            text = text.replace(value, "***")
            text = text.replace(urllib.parse.quote(value, safe=""), "***")
    return text


def host_source(url: str) -> str:
    host = (urllib.parse.urlsplit(url).hostname or "").lower()
    if host not in ALLOWED_HOSTS:
        raise SourceError(f"host not allowed: {host or url}")
    return ALLOWED_HOSTS[host]


class _CheckedRedirect(urllib.request.HTTPRedirectHandler):
    """Follow a redirect only to a host on the fixed list."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        host_source(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


_OPENER = urllib.request.build_opener(_CheckedRedirect)


def _cache_key(url: str) -> str:
    """Cache by URL without keys, so a cache never holds a key and works for every key holder."""
    parts = urllib.parse.urlsplit(url)
    query = [(k, v) for k, v in urllib.parse.parse_qsl(parts.query) if k not in ("api_key",)]
    clean = urllib.parse.urlunsplit(parts._replace(query=urllib.parse.urlencode(sorted(query))))
    return hashlib.sha256(clean.encode()).hexdigest()


class Net:
    """GET with the rules above. ``opener`` can be replaced by a fake in tests."""

    def __init__(self, settings: Settings, opener=None, sleep=time.sleep):
        self.s = settings
        self.opener = opener or _OPENER.open
        self.sleep = sleep
        self._last: dict[str, float] = {}
        self.contacted: list[str] = []   # hosts actually contacted (tests check it)

    def get(self, url: str, max_bytes: int = 40 * 1024 * 1024, use_cache: bool = True,
            retries: int | None = None) -> Reply:
        """``retries`` overrides ``settings.retries`` for this call (the search by meaning asks more often)."""
        source = host_source(url)
        path = Path(self.s.cache_dir) / "http" / (_cache_key(url) + ".json")
        if use_cache and path.exists():
            meta = json.loads(path.read_text(encoding="utf-8"))
            body = (path.with_suffix(".bin")).read_bytes()
            return Reply(body, meta["status"], source, True)
        if self.s.replay:
            raise SourceError("not in the replay cache (replay mode makes no network calls)")
        reply = self._fetch(url, source, max_bytes, self.s.retries if retries is None else retries)
        if use_cache and reply.status == 200:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.with_suffix(".bin").write_bytes(reply.body)
            path.write_text(json.dumps({"status": reply.status, "source": source,
                                        "time": time.strftime("%Y-%m-%dT%H:%M:%S")}), encoding="utf-8")
        return reply

    def _wait_before_retry(self, attempt: int, retry_after: str | None) -> float | None:
        """Seconds to wait after a refused attempt: the server's Retry-After, else 2 s, then 6 s.
        None when the server asks for longer than max_retry_after_s (e.g. the day's credits are used up):
        then waiting does not help, so the request gives up at once and the caller can fall back."""
        try:
            asked = float(retry_after) if retry_after is not None else None
        except ValueError:  # an HTTP date instead of seconds: use our own waits
            asked = None
        if asked is not None and asked >= 0:
            return asked if asked <= self.s.max_retry_after_s else None
        waits = self.s.retry_waits_s
        return float(waits[min(attempt, len(waits) - 1)])

    def _fetch(self, url: str, source: str, max_bytes: int, retries: int) -> Reply:
        last_error = "no answer"
        for attempt in range(retries + 1):
            wait = self.s.pause_s.get(source, 0) - (time.monotonic() - self._last.get(source, -1e9))
            if wait > 0:
                self.sleep(wait)
            self._last[source] = time.monotonic()
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            self.contacted.append(urllib.parse.urlsplit(url).hostname or "")
            try:
                with self.opener(req, timeout=self.s.timeout_s) as resp:
                    body = resp.read(max_bytes + 1)
                    headers = {k.lower(): v for k, v in resp.headers.items()}
                    status = getattr(resp, "status", 200)
                if len(body) > max_bytes:
                    raise SourceError("file too large")
                used = headers.get("x-ratelimit-credits-used")
                left = headers.get("x-ratelimit-remaining")
                return Reply(body, status, source, False,
                             int(float(used)) if used else 0, int(float(left)) if left else None)
            except urllib.error.HTTPError as e:
                last_error = f"HTTP {e.code} from {source}"
                e.close()
                if e.code in (429, 500, 502, 503, 504) and attempt < retries:
                    retry_after = e.headers.get("Retry-After") if e.headers else None
                    wait = self._wait_before_retry(attempt, retry_after)
                    if wait is not None:
                        self.sleep(wait)
                        continue
                raise SourceError(last_error, status=e.code) from None
            except SourceError:
                raise
            except (urllib.error.URLError, TimeoutError, OSError) as e:
                last_error = f"no answer from {source}: {scrub(str(getattr(e, 'reason', e)))}"
                if attempt < retries:
                    self.sleep(2 * (attempt + 1))
                    continue
        raise SourceError(last_error)
