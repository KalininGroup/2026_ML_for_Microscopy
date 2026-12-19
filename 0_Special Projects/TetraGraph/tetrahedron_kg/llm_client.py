"""Zero-dependency Claude API (Anthropic Messages) multimodal client with disk caching and dry-run mode."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import time
import urllib.error
import urllib.request

from .xml_parser import encode_image_for_vision

ANTHROPIC_API_URL = "https://api.anthropic.com/v1/messages"
ANTHROPIC_VERSION = "2023-06-01"
DEFAULT_CLAUDE_MODEL = "claude-haiku-5-5"


def _load_dotenv_key(key_name: str = "ANTHROPIC_API_KEY") -> str:
    """Read key_name from a local .env file at repo root if not set in environment."""
    repo_root = Path(__file__).resolve().parent.parent
    env_path = repo_root / ".env"
    if not env_path.is_file():
        return ""
    for line in env_path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        k, v = s.split("=", 1)
        if k.strip() == key_name:
            return v.strip().strip('"').strip("'")
    return ""


def extract_json_from_text(text: str):
    """Extract and parse the first JSON object or array from noisy LLM text."""
    raw = (text or "").strip()
    if not raw:
        raise ValueError("Empty response text")

    # Strip ```json ... ``` fences if present
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", raw, re.IGNORECASE)
    if fence_match:
        raw = fence_match.group(1).strip()

    # Try direct parse first
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass

    # Find outermost {...} or [...]
    obj_start = raw.find("{")
    arr_start = raw.find("[")
    if obj_start == -1 and arr_start == -1:
        raise ValueError(f"No JSON object or array found in response: {raw[:200]}")

    if arr_start != -1 and (obj_start == -1 or arr_start < obj_start):
        start, end = arr_start, raw.rfind("]")
    else:
        start, end = obj_start, raw.rfind("}")

    if end <= start:
        raise ValueError(f"Malformed JSON bounds in response: {raw[:200]}")

    candidate = raw[start : end + 1]
    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        # Remove trailing commas before } or ]
        cleaned = re.sub(r",\s*([}\]])", r"\1", candidate)
        return json.loads(cleaned)


def _mock_response(task_name: str, user_prompt: str) -> dict | list:
    """Deterministic schema-valid mock responses for --dry-run offline verification."""
    if task_name == "question_gen":
        return {
            "questions": [
                {
                    "question": (
                        "How does the applied heat treatment or deformation condition alter the "
                        "precipitate/grain-boundary microstructure shown in this figure, and how "
                        "does that affect mechanical or oxidation performance?"
                    ),
                    "archetype": "Processing->Structure",
                    "tetrahedron_link": "Processing -> Structure -> Property",
                    "rationale": "Dry-run mock question grounded in figure caption and text.",
                    "answer_hint": "Results section referencing this figure and figure caption",
                },
                {
                    "question": (
                        "What direct microscopy or diffraction evidence in this figure confirms "
                        "the governing microstructural mechanism?"
                    ),
                    "archetype": "Evidence_Verification",
                    "tetrahedron_link": "Characterization -> Structure -> Mechanism",
                    "rationale": "Dry-run evidence verification mock question.",
                    "answer_hint": "Figure caption and Discussion section",
                },
            ]
        }

    if task_name == "qa_answer":
        return {
            "answerable": True,
            "answer": (
                "Dry-run grounded answer: controlled heat treatment/cooling modifies precipitate "
                "morphology and grain-boundary character, which governs local stress distribution "
                "and mechanical properties as verified by microscopy/diffraction."
            ),
            "evidence_quotes": ["Observed microstructural evolution in figure and referencing text."],
            "evidence_sections": ["3 Results"],
            "experimental_protocol_details": {
                "processing_parameters": ["heat treatment / cooling rate control"],
                "characterization_setup": ["SEM/EBSD/TEM characterization"],
            },
            "missing_info": "",
        }

    if task_name == "kg_extract":
        return {
            "triplets": [
                {
                    "node_1": "Ni-based superalloy",
                    "node_1_type": "Material",
                    "node_1_attrs": {"alloy_family": "FCC Ni-based superalloy"},
                    "edge": "undergoes",
                    "node_2": "solution treatment and controlled cooling",
                    "node_2_type": "Processing",
                    "node_2_attrs": {"cooling_rate": {"value": -5, "unit": "°C/min"}},
                    "direction_effect": "applied thermal schedule",
                    "quantitative_context": {"cooling_rate": "-5 °C/min"},
                },
                {
                    "node_1": "solution treatment and controlled cooling",
                    "node_1_type": "Processing",
                    "node_1_attrs": {"cooling_rate": {"value": -5, "unit": "°C/min"}},
                    "edge": "controls_morphology_of",
                    "node_2": "γ' precipitate",
                    "node_2_type": "Structure",
                    "node_2_attrs": {"morphology": "discrete / coherent"},
                    "direction_effect": "promotes controlled precipitate distribution",
                    "quantitative_context": {},
                },
                {
                    "node_1": "γ' precipitate",
                    "node_1_type": "Structure",
                    "node_1_attrs": {"morphology": "discrete / coherent"},
                    "edge": "enhances",
                    "node_2": "mechanical ductility and strength",
                    "node_2_type": "Property",
                    "node_2_attrs": {},
                    "direction_effect": "improves balance",
                    "quantitative_context": {},
                },
                {
                    "node_1": "SEM/EBSD/TEM characterization",
                    "node_1_type": "Characterization",
                    "node_1_attrs": {"technique": "SEM/EBSD/TEM"},
                    "edge": "observes",
                    "node_2": "γ' precipitate",
                    "node_2_type": "Structure",
                    "node_2_attrs": {},
                    "direction_effect": "direct microstructural verification",
                    "quantitative_context": {},
                },
            ]
        }

    if task_name == "kg_refine":
        # Echo extracted triplets cleanly in dry-run
        try:
            parsed = extract_json_from_text(user_prompt)
            if isinstance(parsed, dict) and "triplets" in parsed:
                return parsed
            if isinstance(parsed, list):
                return {"triplets": parsed}
        except Exception:
            pass
        return _mock_response("kg_extract", user_prompt)

    if task_name == "kg_query_synth":
        return {
            "answer": "Dry-run synthesized experimental protocol grounded in retrieved KG paths.",
            "in_graph": True,
            "recommended_processing": ["solution treatment and controlled cooling (-5 °C/min)"],
            "recommended_characterization": ["SEM/EBSD/TEM characterization"],
        }

    return {"ok": True, "dry_run": True}


class ClaudeClient:
    """Anthropic Messages API client supporting vision, retries, disk cache, and dry-run."""

    def __init__(
        self,
        model: str = DEFAULT_CLAUDE_MODEL,
        api_key: str | None = None,
        workspace_id: str | None = None,
        cache_dir: Path | None = None,
        dry_run: bool = False,
        max_retries: int = 5,
        timeout: int = 120,
    ) -> None:
        self.model = model
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY", "") or _load_dotenv_key("ANTHROPIC_API_KEY")
        self.workspace_id = (
            workspace_id
            or os.environ.get("ANTHROPIC_WORKSPACE_ID", "")
            or _load_dotenv_key("ANTHROPIC_WORKSPACE_ID")
        )
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.dry_run = dry_run
        self.max_retries = max_retries
        self.timeout = timeout

    def _cache_key(
        self,
        system_prompt: str,
        user_prompt: str,
        image_paths: list[str],
        task_name: str,
    ) -> str:
        h = hashlib.sha256()
        h.update(self.model.encode("utf-8"))
        h.update(task_name.encode("utf-8"))
        h.update(system_prompt.encode("utf-8"))
        h.update(user_prompt.encode("utf-8"))
        for ip in image_paths:
            h.update(str(ip).encode("utf-8"))
        return h.hexdigest()

    def complete_text(
        self,
        system_prompt: str,
        user_prompt: str,
        image_paths: list[str] | None = None,
        max_tokens: int = 4096,
        temperature: float = 0.0,
        task_name: str = "generic",
    ) -> str:
        """Send a text or multimodal request to Claude and return response text."""
        imgs = [p for p in (image_paths or []) if p and Path(p).is_file()]
        if self.dry_run:
            return json.dumps(_mock_response(task_name, user_prompt), ensure_ascii=False)

        if not self.api_key:
            raise RuntimeError(
                "ANTHROPIC_API_KEY is not set. Export ANTHROPIC_API_KEY or pass --dry-run for offline testing."
            )

        cache_file = None
        if self.cache_dir:
            key = self._cache_key(system_prompt, user_prompt, imgs, task_name)
            cache_file = self.cache_dir / f"{task_name}_{key}.json"
            if cache_file.is_file():
                cached = json.loads(cache_file.read_text(encoding="utf-8"))
                return cached["text"]

        content_blocks: list[dict] = []
        for ip in imgs[:4]:
            b64, media_type = encode_image_for_vision(ip)
            content_blocks.append(
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": media_type,
                        "data": b64,
                    },
                }
            )
        content_blocks.append({"type": "text", "text": user_prompt})

        payload = {
            "model": self.model,
            "max_tokens": max_tokens,
            "system": system_prompt,
            "messages": [{"role": "user", "content": content_blocks}],
        }

        data = json.dumps(payload).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "x-api-key": self.api_key,
            "anthropic-version": ANTHROPIC_VERSION,
        }
        if self.workspace_id:
            headers["anthropic-workspace-id"] = self.workspace_id

        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            req = urllib.request.Request(ANTHROPIC_API_URL, data=data, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                text_parts = [
                    blk.get("text", "")
                    for blk in body.get("content", [])
                    if blk.get("type") == "text"
                ]
                out_text = "\n".join(text_parts).strip()
                if cache_file and body.get("stop_reason") != "max_tokens":
                    fd, tmp_name = tempfile.mkstemp(
                        prefix=f".{cache_file.stem}.",
                        suffix=".tmp",
                        dir=str(cache_file.parent),
                    )
                    try:
                        with os.fdopen(fd, "w", encoding="utf-8") as tmp_f:
                            json.dump({"model": self.model, "task": task_name, "text": out_text}, tmp_f, indent=2)
                        os.replace(tmp_name, cache_file)
                    except Exception:
                        if os.path.exists(tmp_name):
                            os.unlink(tmp_name)
                        raise
                return out_text
            except urllib.error.HTTPError as exc:
                err_body = ""
                try:
                    err_body = exc.read().decode("utf-8", errors="replace").strip()
                except Exception:
                    pass
                detail = f"HTTP {exc.code} {exc.reason}: {err_body}" if err_body else str(exc)
                if exc.code in (400, 401, 403, 404):
                    raise RuntimeError(f"Claude API error ({detail})") from exc
                last_err = RuntimeError(detail)
                if attempt + 1 < self.max_retries:
                    retry_after = exc.headers.get("retry-after") if exc.headers else None
                    try:
                        delay = float(retry_after) if retry_after else min(30.0, float(2 ** (attempt + 1)))
                    except ValueError:
                        delay = min(30.0, float(2 ** (attempt + 1)))
                    time.sleep(delay)
            except (urllib.error.URLError, TimeoutError) as exc:
                last_err = exc
                if attempt + 1 < self.max_retries:
                    time.sleep(2 ** attempt)

        raise RuntimeError(f"Claude API request failed after {self.max_retries} attempts: {last_err}")

    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        image_paths: list[str] | None = None,
        max_tokens: int = 4096,
        temperature: float = 0.0,
        task_name: str = "generic",
    ):
        """Send a request to Claude and parse JSON from the response."""
        text = self.complete_text(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            image_paths=image_paths,
            max_tokens=max_tokens,
            temperature=temperature,
            task_name=task_name,
        )
        return extract_json_from_text(text)
