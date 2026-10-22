# -*- coding: utf-8 -*-
"""Grid construction for the RotBench pipeline.

Given an input image, build a single composite image containing 4 options
(A, B, C, D), each showing the image rotated to a different angle
(0, 90, 180 or 270 degrees, counter-clockwise). The model must choose the
letter of the option that shows the upright (correct) version.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from PIL import Image, ImageDraw, ImageFont

ROTATIONS: tuple[int, ...] = (0, 90, 180, 270)
CHOICE_LETTERS: tuple[str, ...] = ("A", "B", "C", "D")


def rotate_image(image: Image.Image, angle: int) -> Image.Image:
    """Rotate ``image`` counter-clockwise by ``angle`` degrees (0/90/180/270)."""
    if angle not in ROTATIONS:
        raise ValueError(f"Unsupported angle: {angle} (expected one of {ROTATIONS})")
    if angle == 0:
        return image.copy()
    return image.rotate(angle, expand=True)


@dataclass(frozen=True)
class ChoiceMapping:
    """Letter -> angle mapping for one grid request, kept for scoring."""

    mapping: dict[str, int]

    def angle_for(self, letter: str) -> int:
        """Return the angle assigned to ``letter``."""
        return self.mapping[letter]

    def letter_for(self, angle: int) -> str:
        """Return the letter assigned to ``angle`` (the correct answer if ``angle`` is gt)."""
        for letter, ang in self.mapping.items():
            if ang == angle:
                return letter
        raise KeyError(f"No letter for angle {angle}")


def make_choice_mapping(rng: random.Random | None = None) -> ChoiceMapping:
    """Shuffle angle-to-letter assignment (like the official repo does)."""
    rng = rng or random.Random()
    shuffled = list(ROTATIONS)
    rng.shuffle(shuffled)
    return ChoiceMapping(mapping=dict(zip(CHOICE_LETTERS, shuffled, strict=True)))


@dataclass(frozen=True)
class Grid:
    """A composite image with 4 rotated options labelled A-D."""

    image: Image.Image
    mapping: ChoiceMapping
    option_images: dict[str, Image.Image]

    @property
    def letters(self) -> tuple[str, ...]:
        return tuple(sorted(self.option_images))

    def upright_letter(self, gt: int) -> str:
        """Letter whose panel undoes a hidden rotation ``gt`` (shows the original).

        The correction that restores the upright original is ``(360 - gt) % 360``.
        """
        return self.mapping.letter_for((360 - gt) % 360)


def build_grid(
    image: Image.Image,
    mapping: ChoiceMapping | None = None,
    *,
    label_height: int = 40,
    font_size: int = 28,
    background: str = "white",
    label_color: str = "black",
    spacing: int = 24,
    outer_padding: int = 24,
) -> Grid:
    """Compose a 2x2 grid with the image rotated to the 4 mapped angles.

    Panel order: A top-left, B top-right, C bottom-left, D bottom-right.
    """
    return _build_layout(image, mapping, cols=2, label_height=label_height,
                         font_size=font_size, background=background,
                         label_color=label_color, spacing=spacing,
                         outer_padding=outer_padding)


def build_grid_horizontal(
    image: Image.Image,
    mapping: ChoiceMapping | None = None,
    **kwargs,
) -> Grid:
    """Compose a 1x4 row: A B C D side by side. Ablation for layout artifacts."""
    return _build_layout(image, mapping, cols=4, **kwargs)


def _build_layout(
    image: Image.Image,
    mapping: ChoiceMapping | None,
    *,
    cols: int,
    label_height: int = 40,
    font_size: int = 28,
    background: str = "white",
    label_color: str = "black",
    spacing: int = 24,
    outer_padding: int = 24,
) -> Grid:
    """Generic N-column layout supporting 2 (2x2) or 4 (1x4)."""
    mapping = mapping or make_choice_mapping()
    image = image.convert("RGB")
    if cols not in (2, 4):
        raise ValueError(f"cols must be 2 or 4, got {cols}")

    cell_w = max(rotate_image(image, a).size[0] for a in ROTATIONS)
    cell_h = max(rotate_image(image, a).size[1] for a in ROTATIONS)
    option_images = {L: rotate_image(image, mapping.mapping[L]) for L in CHOICE_LETTERS}

    rows = 2 if cols == 2 else 1
    total_w = cols * cell_w + (cols - 1) * spacing + 2 * outer_padding
    total_h = rows * (cell_h + label_height) + (rows - 1) * spacing + 2 * outer_padding
    canvas = Image.new("RGB", (total_w, total_h), color=background)
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.load_default(size=font_size)
    except TypeError:  # Pillow < 10.1 fallback
        font = ImageFont.load_default()

    if cols == 2:
        positions = {
            "A": (outer_padding, outer_padding),
            "B": (outer_padding + cell_w + spacing, outer_padding),
            "C": (outer_padding, outer_padding + cell_h + label_height + spacing),
            "D": (outer_padding + cell_w + spacing, outer_padding + cell_h + label_height + spacing),
        }
    else:  # 1x4
        positions = {
            L: (outer_padding + i * (cell_w + spacing), outer_padding)
            for i, L in enumerate(CHOICE_LETTERS)
        }
    for letter, (x, y) in positions.items():
        img = option_images[letter]
        ox = x + (cell_w - img.size[0]) // 2
        oy = y + (cell_h - img.size[1]) // 2
        canvas.paste(img, (ox, oy))
        draw.rectangle(
            [x, y + cell_h, x + cell_w, y + cell_h + label_height],
            fill=background,
        )
        draw.text(
            (x + cell_w // 2, y + cell_h + label_height // 2),
            letter,
            fill=label_color,
            font=font,
            anchor="mm",
        )

    return Grid(image=canvas, mapping=mapping, option_images=option_images)


def extract_option_image(grid: Grid, letter: str) -> Image.Image:
    """Return the (rotated) image shown in the panel for ``letter``."""
    if letter not in grid.option_images:
        raise KeyError(f"Unknown option letter: {letter!r}")
    return grid.option_images[letter]