# -*- coding: utf-8 -*-
"""Smoke tests for geometry, metrics and scoring consistency."""

import random

import numpy as np
import pytest
from PIL import Image

from rotbench.data.rotations import angle_to_label, label_to_angle
from rotbench.evaluation.metrics import (
    expected_calibration_error,
    is_correct,
    is_correct_soft,
    majority_vote,
)
from rotbench.pipeline.grid import (
    ChoiceMapping,
    build_grid,
    extract_option_image,
    make_choice_mapping,
    rotate_image,
)
from rotbench.pipeline.rotation_pipeline import summarize

GT_ANGLES = (0, 90, 180, 270)
M = {"A": 0, "B": 90, "C": 180, "D": 270}


@pytest.fixture
def probe_image() -> Image.Image:
    img = Image.new("RGB", (40, 20), "white")
    arr = np.array(img)
    arr[2:8, 2:8] = [255, 0, 0]
    return Image.fromarray(arr)


def test_pil_rotate_is_counter_clockwise(probe_image):
    H, W = 20, 40
    expected = {
        0:   ("top", "left"),
        90:  ("bottom", "left"),   # CCW: TL -> BL
        180: ("bottom", "right"),  # TL -> BR
        270: ("top", "right"),     # TL -> TR
    }
    for angle, (v, h) in expected.items():
        r = np.asarray(rotate_image(probe_image, angle))
        ys, xs = np.where((r[:, :, 0] == 255) & (r[:, :, 1] == 0) & (r[:, :, 2] == 0))
        H2, W2 = r.shape[:2]
        got_v = "top" if ys.mean() < H2 / 2 else "bottom"
        got_h = "left" if xs.mean() < W2 / 2 else "right"
        assert (got_v, got_h) == (v, h), f"angle {angle}: red at ({got_v}, {got_h}), expected ({v}, {h})"


def test_upright_letter_recovers_original(probe_image):
    rng = random.Random(0)
    for _ in range(50):
        mapping = make_choice_mapping(rng)
        for gt in GT_ANGLES:
            g = build_grid(rotate_image(probe_image, gt), ChoiceMapping(mapping=dict(mapping.mapping)))
            letter = g.upright_letter(gt)
            angle = g.mapping.angle_for(letter)
            assert (gt + angle) % 360 == 0
            panel = extract_option_image(g, letter)
            expected = rotate_image(rotate_image(probe_image, gt), angle)
            assert np.array_equal(np.asarray(panel), np.asarray(expected))


def test_angle_label_roundtrip():
    assert angle_to_label(-90) == "270"
    assert angle_to_label(450) == "90"
    assert label_to_angle("180") == 180
    with pytest.raises(ValueError):
        angle_to_label(45)


def test_exact_and_soft():
    hit = {"gt": 90, "pred_letter": "B", "mapping": M}           # mapping picks 90
    assert is_correct(hit) and is_correct_soft(hit)
    wrong_group = {"gt": 90, "pred_letter": "C", "mapping": M}   # 90 vs 180
    assert not is_correct(wrong_group) and not is_correct_soft(wrong_group)
    same_group = {"gt": 90, "pred_letter": "D", "mapping": M}    # 90 vs 270 — same soft group
    assert not is_correct(same_group) and is_correct_soft(same_group)


def test_ece_uses_ground_truth():
    wrong_confident = [{"A": 0.99, "B": 0.01}] * 10
    assert expected_calibration_error(wrong_confident, [0] * 10) == pytest.approx(0.99, abs=1e-2)
    perfect = [{"A": 1.0, "B": 0.0}, {"A": 0.0, "B": 1.0}]
    assert expected_calibration_error(perfect, [1, 1]) == 0.0


def test_majority_vote_tie_rule_is_deterministic_and_ground_truth_free():
    assert majority_vote({}) is None
    assert majority_vote({90: 2, 270: 2, 0: 1}) == 90
    assert majority_vote({270: 1, 0: 2, 90: 2}) == 0
    assert majority_vote({180: 3, 0: 1}) == 180


def test_summarize_consistency():
    from rotbench.pipeline.rotation_pipeline import PipelineResult

    res = [
        PipelineResult("x", 90, M, "D", 270, True, False, {"A": .25, "B": .25, "C": .25, "D": .25}, .25, 1, 1),
        PipelineResult("y", 90, M, "A", 0, False, False, {"A": .25, "B": .25, "C": .25, "D": .25}, .25, 1, 1),
    ]
    s = summarize(res)
    assert s["n"] == 2 and s["errors"] == 0
    assert s["accuracy"] == 0.5
    assert s["accuracy_per_correction"] == {270: 0.5}
