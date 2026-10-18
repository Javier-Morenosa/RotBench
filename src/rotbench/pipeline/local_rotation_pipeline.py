# -*- coding: utf-8 -*-
"""RotBench pipelines against a *local* Ollama VLM.

Same grid construction and scoring as the cloud pipeline; the decision step
is a free-text prompt whose reply is parsed for a unique A-D letter. Soft
probabilities are unavailable here — the ECE is computed on `correct` only
when probabilities exist.
"""

from __future__ import annotations

from dataclasses import dataclass

from PIL import Image

from rotbench.evaluation.metrics import ANGLE_GROUPS
from rotbench.pipeline.grid import Grid, extract_option_image, rotate_image
from rotbench.pipeline.local_ollama_client import chat, encode_pil, parse_choice_letter

LOCAL_QUESTION = (
    "An input image was rotated counter-clockwise by a hidden angle in "
    "{0, 90, 180, 270}. The attached composite shows the result under four "
    "candidate corrections, labelled A-D.\n\n"
    "Which panel (A, B, C or D) shows the image corrected back to its "
    "upright, right-side-up orientation? Reply with exactly one letter."
)


@dataclass
class LocalResult:
    """One grid round against a local VLM."""

    image_name: str
    gt: int
    mapping: dict[str, int]
    pred_letter: str | None
    predicted_angle: int | None
    correct: bool
    correct_soft: bool
    prompt_eval_count: int
    eval_count: int
    raw_text: str
    error: str | None = None


class LocalVLMPipeline:
    """Build grids and query a local Ollama vision model."""

    def __init__(
        self,
        model: str = "qwen2.5vl:7b",
        *,
        base_url: str = "http://localhost:11434",
        upscale: float = 1.0,
    ) -> None:
        self.model = model
        self.base_url = base_url
        self.upscale = upscale

    def run_one(self, image: Image.Image, gt: int, image_name: str = "") -> LocalResult:
        from rotbench.pipeline.grid import build_grid, make_choice_mapping

        if self.upscale != 1.0:
            w, h = image.size
            image = image.resize((int(w * self.upscale), int(h * self.upscale)), Image.LANCZOS)
        grid: Grid = build_grid(rotate_image(image, gt), make_choice_mapping())
        expected_correction = (360 - gt) % 360
        correct_letter = grid.mapping.letter_for(expected_correction)
        try:
            response = chat(
                model=self.model,
                prompt=LOCAL_QUESTION,
                images=[encode_pil(grid.image)],
                base_url=self.base_url,
            )
        except Exception as exc:  # noqa: BLE001
            return LocalResult(
                image_name=image_name, gt=gt, mapping=dict(grid.mapping.mapping),
                pred_letter=None, predicted_angle=None, correct=False, correct_soft=False,
                prompt_eval_count=0, eval_count=0, raw_text="", error=str(exc),
            )

        text = response.get("message", {}).get("content", "")
        pred_letter = parse_choice_letter(text)
        if pred_letter is None or pred_letter not in grid.mapping.mapping:
            return LocalResult(
                image_name=image_name, gt=gt, mapping=dict(grid.mapping.mapping),
                pred_letter=pred_letter, predicted_angle=None, correct=False, correct_soft=False,
                prompt_eval_count=int(response.get("prompt_eval_count", 0)),
                eval_count=int(response.get("eval_count", 0)),
                raw_text=text, error=f"unparseable_choice:{text[:80]!r}",
            )

        predicted_angle = grid.mapping.angle_for(pred_letter)
        chosen = extract_option_image(grid, pred_letter)
        _ = chosen  # pixel comparison diagnostic left to the caller; not scored here
        soft_ok = ANGLE_GROUPS[predicted_angle] == ANGLE_GROUPS[expected_correction]
        return LocalResult(
            image_name=image_name,
            gt=gt,
            mapping=dict(grid.mapping.mapping),
            pred_letter=pred_letter,
            predicted_angle=predicted_angle,
            correct=pred_letter == correct_letter,
            correct_soft=soft_ok,
            prompt_eval_count=int(response.get("prompt_eval_count", 0)),
            eval_count=int(response.get("eval_count", 0)),
            raw_text=text,
        )
