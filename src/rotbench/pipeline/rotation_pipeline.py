# -*- coding: utf-8 -*-
"""End-to-end RotBench pipeline.

For each input image (an original image rotated by a hidden ground-truth
angle): build an A/B/C/D grid of the 4 canonical orientations, ask a cloud
decision model to pick the letter that shows the upright version, apply the
chosen orientation programatically, and evaluate against the dataset.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any, Iterable

from PIL import Image

from rotbench.evaluation.metrics import (
    ANGLE_GROUPS,
    accuracy_per_angle,
    expected_calibration_error,
    overall_accuracy,
    soft_accuracy,
)
from rotbench.pipeline.grid import (
    Grid,
    build_grid,
    extract_option_image,
    make_choice_mapping,
    rotate_image,
)
from rotbench.pipeline.ollama_client import DecisionResult, encode_image, system_one

QUESTION_NAME = "rotation"
STATE_TEMPLATE = (
    "An input image was rotated counter-clockwise by a hidden angle in {0, 90, 180, 270}. "
    "The attached composite shows the result under four candidate corrections, labelled A-D."
)
INSTRUCTIONS = (
    "Which panel (A, B, C or D) shows the image corrected back to its "
    "upright, right-side-up orientation? Choose exactly one letter."
)


@dataclass
class PipelineResult:
    """Outcome of one grid-inference-evaluation round."""

    image_name: str
    gt: int                       # hidden rotation applied to the input image
    mapping: dict[str, int]       # letter -> correction angle in the grid
    pred_letter: str | None
    predicted_angle: int | None   # correction angle implied by the chosen letter
    correct: bool
    correct_soft: bool
    probabilities: dict[str, float]
    confidence: float
    input_tokens: int
    output_tokens: int
    similarity: float | None = None   # MSE similarity of applied-vs-original
    error: str | None = None
    raw: dict[str, Any] = field(default_factory=dict, repr=False)


class RotationPipeline:
    """Build grids from rotated inputs, query a decision model, and score it."""

    def __init__(
        self,
        model: str = "clef",
        *,
        base_url: str = "https://ollama.com",
        api_key: str | None = None,
        seed: int | None = None,
        upscale: float = 1.0,
    ) -> None:
        self.model = model
        self.base_url = base_url
        self.api_key = api_key
        self.rng = random.Random(seed)
        self.upscale = upscale

    # -- pipeline steps --------------------------------------------------
    def build_task_grid(self, image: Image.Image, seed: int | None = None) -> Grid:
        """Composite image with the input shown under the 4 corrections.

        The correct correction for a hidden gt is ``(360 - gt) % 360``.
        The mapping is shuffled and returned for scoring.
        """
        mapping = make_choice_mapping(self.rng if seed is None else random.Random(seed))
        return build_grid(image, mapping)

    def query(self, grid: Grid) -> DecisionResult:
        """Send the grid to the cloud decision model and parse the reply."""
        criteria = {letter: f"Panel labelled {letter}" for letter in grid.letters}
        response = system_one(
            model=self.model,
            state=STATE_TEMPLATE,
            questions={QUESTION_NAME: {"type": "choice", "instructions": INSTRUCTIONS, "criteria": criteria}},
            images=[encode_image(grid.image)],
            api_key=self.api_key,
            base_url=self.base_url,
        )
        answer = response["answers"][QUESTION_NAME]
        return DecisionResult(
            choice=str(answer["choice"]),
            probabilities={str(k): float(v) for k, v in answer.get("probabilities", {}).items()},
            confidence=float(answer.get("confidence", 0.0)),
            input_tokens=int(response.get("usage", {}).get("input_tokens", 0)),
            output_tokens=int(response.get("usage", {}).get("output_tokens", 0)),
            raw=response,
        )

    def run_one(
        self,
        image: Image.Image,
        gt: int,
        image_name: str = "",
        *,
        seed: int | None = None,
    ) -> PipelineResult:
        """Full round for one input image rotated by the hidden angle ``gt``.

        ``seed`` pins the letter shuffling of this request (for multi-run
        experiments); ``None`` uses the pipeline's shared RNG.
        """
        rotated_in = rotate_image(image, gt)
        if self.upscale != 1.0:
            w, h = rotated_in.size
            rotated_in = rotated_in.resize((int(w * self.upscale), int(h * self.upscale)), Image.LANCZOS)
        if seed is None:
            grid = self.build_task_grid(rotated_in)
        else:
            grid = build_grid(rotated_in, make_choice_mapping(random.Random(seed)))

        correct_letter = grid.upright_letter(gt)  # letter undoing the hidden rotation
        try:
            decision = self.query(grid)
        except Exception as exc:  # noqa: BLE001 - surface the error in results
            return PipelineResult(
                image_name=image_name,
                gt=gt,
                mapping=dict(grid.mapping.mapping),
                pred_letter=None,
                predicted_angle=None,
                correct=False,
                correct_soft=False,
                probabilities={},
                confidence=0.0,
                input_tokens=0,
                output_tokens=0,
                error=str(exc),
            )

        pred_letter = decision.choice
        # Guard against off-rubric replies (empty string, "A)" etc.): score as error-free miss.
        if pred_letter not in grid.mapping.mapping:
            return PipelineResult(
                image_name=image_name,
                gt=gt,
                mapping=dict(grid.mapping.mapping),
                pred_letter=pred_letter,
                predicted_angle=None,
                correct=False,
                correct_soft=False,
                probabilities=decision.probabilities,
                confidence=decision.confidence,
                input_tokens=decision.input_tokens,
                output_tokens=decision.output_tokens,
                error=f"invalid_choice:{pred_letter!r}",
                raw=decision.raw,
            )
        predicted_angle = grid.mapping.angle_for(pred_letter)

        # The correct correction for a hidden gt is the counter-rotation.
        expected_correction = (360 - gt) % 360
        correct_letter = grid.mapping.letter_for(expected_correction)

        # Programmatically correct the input with the chosen orientation...
        # and evaluate how well it matches the dataset original.
        import numpy as np  # local import to keep module import graph light

        chosen = extract_option_image(grid, pred_letter)
        # Diagnostic only: dims differ from the original for non-square images
        # after a 90/270 correction, so we resize before the MSE.
        mse = float(
            np.mean((np.asarray(chosen, dtype="float32") - np.asarray(image.convert("RGB").resize(chosen.size), dtype="float32")) ** 2)
        )
        # Paper-style soft accuracy: upright (0/180) vs sideways (90/270).
        soft_ok = ANGLE_GROUPS[predicted_angle] == ANGLE_GROUPS[expected_correction]

        return PipelineResult(
            image_name=image_name,
            gt=gt,
            mapping=dict(grid.mapping.mapping),
            pred_letter=pred_letter,
            predicted_angle=predicted_angle,
            correct=pred_letter == correct_letter,
            correct_soft=soft_ok,
            probabilities=decision.probabilities,
            confidence=decision.confidence,
            input_tokens=decision.input_tokens,
            output_tokens=decision.output_tokens,
            similarity=mse,
            raw=decision.raw,
        )

    def run(
        self,
        items: Iterable[tuple[Image.Image, int | None, str]],
    ) -> list[PipelineResult]:
        """Run the pipeline over ``(image, gt, name)`` triples."""
        return [self.run_one(image, gt, name) for image, gt, name in items]


def summarize(results: list[PipelineResult]) -> dict[str, Any]:
    """Aggregate metrics over a list of pipeline results."""
    ok = [r for r in results if r.error is None]
    if not ok:
        return {"n": len(results), "errors": len(results)}
    rows = [
        {
            "pred_letter": r.pred_letter,
            "mapping": r.mapping,
            "gt": (360 - r.gt) % 360,  # correction equivalent for metrics
        }
        for r in ok
    ]
    has_probs = [r for r in ok if r.probabilities]
    return {
        "n": len(results),
        "errors": len(results) - len(ok),
        "accuracy": overall_accuracy(rows),
        "soft_accuracy": soft_accuracy(rows),
        "accuracy_per_correction": accuracy_per_angle(rows),
        "ece": (
            expected_calibration_error(
                [r.probabilities for r in has_probs],
                [r.correct for r in has_probs],
            )
            if has_probs
            else None
        ),
        "mean_similarity_mse": (
            sum(r.similarity for r in ok if r.similarity is not None)
            / max(1, sum(r.similarity is not None for r in ok))
        ),
    }