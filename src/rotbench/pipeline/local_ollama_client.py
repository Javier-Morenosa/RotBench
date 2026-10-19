# -*- coding: utf-8 -*-
"""Client for local Ollama vision models (chat API with images)."""

from __future__ import annotations

import base64
import io
import json
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any

DEFAULT_LOCAL_URL = "http://localhost:11434"


class LocalOllamaError(RuntimeError):
    """Raised when the local Ollama request fails."""


def encode_pil(image: Any, *, quality: int = 90) -> str:
    """Encode a PIL image as base64 JPEG."""
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="JPEG", quality=quality)
    return base64.b64encode(buffer.getvalue()).decode()


def chat(
    *,
    model: str,
    prompt: str,
    images: list[str] | None = None,
    base_url: str = DEFAULT_LOCAL_URL,
    timeout: int = 300,
    options: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """POST /api/chat with one or more base64 images. Returns the parsed JSON."""
    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt, "images": images or []}],
        "stream": False,
    }
    if options:
        payload["options"] = options
    request = urllib.request.Request(
        f"{base_url.rstrip('/')}/api/chat",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "User-Agent": "rotbench/0.1"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode())
    except urllib.error.HTTPError as exc:  # surfaced verbatim: model missing, OOM...
        raise LocalOllamaError(f"HTTP {exc.code}: {exc.read().decode(errors='replace')[:400]}") from exc
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        raise LocalOllamaError(f"Request failed: {exc}") from exc


def parse_choice_letter(text: str, letters: tuple[str, ...] = ("A", "B", "C", "D")) -> str | None:
    """Extract a single A-D letter from a free-text reply.

    Accepts formats like 'B', 'B.', 'The answer is (B)', '**C** panel'.
    Returns ``None`` when no unique letter can be recovered.
    """
    if not text:
        return None
    found = re.findall(rf"\b([{''.join(letters)}])\b", text.upper())
    unique = list(dict.fromkeys(found))
    return unique[0] if len(unique) == 1 else None
