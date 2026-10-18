# -*- coding: utf-8 -*-
"""Minimal client for Ollama Cloud decision models (System One API).

Decision models score a set of typed questions against a state (optionally
with images) in a single forward pass. For the RotBench pipeline we use one
``choice`` question whose options are the letters A-D; the model returns the
chosen letter plus per-option probabilities.
"""

from __future__ import annotations

import base64
import io
import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_BASE_URL = "https://ollama.com"


class OllamaError(RuntimeError):
    """Raised when the Ollama Cloud API request fails."""


@dataclass(frozen=True)
class DecisionResult:
    """Parsed response of a System One ``choice`` question."""

    choice: str
    probabilities: dict[str, float]
    confidence: float
    input_tokens: int
    output_tokens: int
    raw: dict[str, Any]


def load_api_key(env_var: str = "OLLAMA_API_KEY", key_file: str = "~/.ollama_api_key") -> str:
    """Read the Ollama API key from the environment or a protected key file.

    Never logs or returns diagnostics containing the key value.
    """
    key = os.environ.get(env_var, "").strip()
    if not key:
        path = Path(key_file).expanduser()
        if path.is_file():
            key = path.read_text().strip()
    if not key:
        raise OllamaError(
            f"No Ollama API key: set env var {env_var!r} or create {key_file!r}"
        )
    return key


def encode_image(image: Any, *, quality: int = 90) -> str:
    """Encode a PIL image (or raw bytes/path) as base64 JPEG for the API."""
    if isinstance(image, (bytes, bytearray)):
        return base64.b64encode(bytes(image)).decode()
    # PIL.Image (imported lazily to keep the import graph light).
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="JPEG", quality=quality)
    return base64.b64encode(buffer.getvalue()).decode()


def system_one(
    *,
    model: str,
    state: str,
    questions: dict[str, dict[str, Any]],
    images: list[str] | None = None,
    api_key: str | None = None,
    base_url: str = DEFAULT_BASE_URL,
    timeout: int = 120,
    max_retries: int = 3,
) -> dict[str, Any]:
    """Call the Ollama Cloud ``/v1/systemone`` endpoint.

    Parameters
    ----------
    model:
        Model name (e.g. "clef"). Cloud models need no download.
    state:
        Text describing the state to judge.
    questions:
        Mapping of question name -> question spec (``type``, ``instructions``,
        ``criteria``...). See https://docs.ollama.com/capabilities/decision.
    images:
        Optional list of base64-encoded PNG/JPEG/WebP images shared by all questions.
    """
    key = api_key or load_api_key()
    payload: dict[str, Any] = {"model": model, "state": state, "questions": questions}
    if images:
        payload["images"] = images

    last_error: Exception | None = None
    for attempt in range(max_retries):
        try:
            request = urllib.request.Request(
                f"{base_url.rstrip('/')}/v1/systemone",
                data=json.dumps(payload).encode(),
                headers={
                    "Authorization": f"Bearer {key}",
                    "Content-Type": "application/json",
                },
                method="POST",
            )
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.loads(response.read().decode())
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode(errors="replace")[:500]
            last_error = OllamaError(f"HTTP {exc.code}: {detail}")
            if exc.code < 500 and exc.code != 429:
                break  # client errors are not retryable (except rate limiting)
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            last_error = OllamaError(f"Request failed: {exc}")
    raise last_error or OllamaError("Unknown request failure")


def ask_choice(
    *,
    model: str,
    question_name: str,
    instructions: str,
    criteria: dict[str, str | None],
    state: str = "",
    image=None,
    api_key: str | None = None,
    base_url: str = DEFAULT_BASE_URL,
    timeout: int = 120,
) -> DecisionResult:
    """Convenience wrapper: one choice question, optionally with one image."""
    encoded = [encode_image(image)] if image is not None else None
    response = system_one(
        model=model,
        state=state,
        questions={
            question_name: {
                "type": "choice",
                "instructions": instructions,
                "criteria": criteria,
            }
        },
        images=encoded,
        api_key=api_key,
        base_url=base_url,
        timeout=timeout,
    )
    answer = response["answers"][question_name]
    probabilities = {str(k): float(v) for k, v in answer.get("probabilities", {}).items()}
    return DecisionResult(
        choice=str(answer["choice"]),
        probabilities=probabilities,
        confidence=float(answer.get("confidence", 0.0)),
        input_tokens=int(response.get("usage", {}).get("input_tokens", 0)),
        output_tokens=int(response.get("usage", {}).get("output_tokens", 0)),
        raw=response,
    )