"""Experiment 8 — grid layout ablation: 1x4 horizontal vs 2x2.

Question: is the gain from the A/B/C/D grid an artifact of the 2x2 layout
(e.g. panel D being bottom-right is visually salient), or does the gain
survive a flat 1x4 row layout? Same cloud models, same dataset, same grid
semantics — only the panel arrangement changes.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import random
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd
from tqdm.auto import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from common import GT_ANGLES, aggregate, get_images, overall  # noqa: E402

from rotbench.pipeline.grid import (
    ChoiceMapping, build_grid, build_grid_horizontal, make_choice_mapping, rotate_image,
)  # noqa: E402
from rotbench.pipeline.ollama_client import load_api_key  # noqa: E402

CLOUD_URL = "https://ollama.com/v1/systemone"
GRID_PROMPT_STATE = (
    "An input image was rotated counter-clockwise by a hidden angle in {0, 90, 180, 270}. "
    "The attached composite shows the result under four candidate corrections, labelled A-D."
)
GRID_PROMPT_INSTRUCTIONS = (
    "Which panel (A, B, C or D) shows the image corrected back to its "
    "upright, right-side-up orientation? Choose exactly one letter."
)


@dataclass
class Row:
    image_name: str
    run: int
    gt: int
    layout: str           # "2x2" or "1x4"
    mapping: dict         # letter -> correction angle, retained for auditing
    pred_letter: str | None
    predicted_angle: int | None
    correct: bool
    confidence: float
    probabilities: dict
    raw_text: str
    error: str | None = None


def encode(pil_img) -> str:
    buf = io.BytesIO()
    pil_img.convert("RGB").save(buf, format="JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode()


def query_systemone(model: str, image_b64: str, api_key: str) -> dict:
    payload = {
        "model": model,
        "state": GRID_PROMPT_STATE,
        "images": [image_b64],
        "questions": {
            "rotation": {
                "type": "choice",
                "instructions": GRID_PROMPT_INSTRUCTIONS,
                "criteria": {L: f"Panel labelled {L}" for L in "ABCD"},
            }
        },
    }
    req = urllib.request.Request(
        CLOUD_URL, data=json.dumps(payload).encode(),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read().decode())


def run_one(image, gt, run, layout, model, api_key, seed) -> Row:
    rotated = rotate_image(image, gt)
    mapping = make_choice_mapping(random.Random(seed))
    grid = (build_grid if layout == "2x2" else build_grid_horizontal)(rotated, mapping)
    expected_correction = (360 - gt) % 360
    correct_letter = mapping.letter_for(expected_correction)
    try:
        resp = query_systemone(model, encode(grid.image), api_key)
        ans = resp["answers"]["rotation"]
        letter = str(ans["choice"])
        probs = {str(k): float(v) for k, v in ans.get("probabilities", {}).items()}
        return Row(
            image_name="", run=run, gt=gt, layout=layout,
            mapping=dict(mapping.mapping),
            pred_letter=letter,
            predicted_angle=mapping.angle_for(letter) if letter in mapping.mapping else None,
            correct=(letter == correct_letter),
            confidence=float(ans.get("confidence", 0.0)),
            probabilities=probs, raw_text=letter, error=None,
        )
    except Exception as exc:
        return Row(
            image_name="", run=run, gt=gt, layout=layout,
            mapping=dict(mapping.mapping),
            pred_letter=None, predicted_angle=None,
            correct=False, confidence=0.0, probabilities={}, raw_text="", error=str(exc),
        )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="clef")
    p.add_argument("--layout", choices=["2x2", "1x4"], required=True)
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--run-offset", type=int, default=0,
                   help="first run index; useful for splitting a long run into resumable chunks")
    p.add_argument("--n-images", type=int, default=50)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--dataset", default="tianyin/RotBench")
    p.add_argument("--split", default="small")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    key = load_api_key()
    images = get_images(args.dataset, split=args.split, n=args.n_images)
    print(f"{len(images)} imgs x 4 rot x {args.runs} runs [{args.layout}] = "
          f"{len(images)*4*args.runs} requests")

    rows: list[Row] = []
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {}
        for run in range(args.run_offset, args.run_offset + args.runs):
            for i, ex in enumerate(images):
                for gt in GT_ANGLES:
                    seed = run * 10_000 + i * 4 + gt
                    fut = pool.submit(run_one, ex["image"], gt, run, args.layout,
                                     args.model, key, seed)
                    futures[fut] = (run, ex["image_name"], gt)
        for fut in tqdm(as_completed(futures), total=len(futures)):
            run, name, gt = futures[fut]
            r = fut.result()
            r.image_name, r.run, r.gt = name, run, gt
            rows.append(r)

    df = pd.DataFrame(asdict(r) for r in rows)
    # pyarrow chokes on empty dict columns; keep them out of parquet
    df = df.drop(columns=[c for c in df.columns if df[c].apply(lambda v: isinstance(v, dict)).all() and (df[c].apply(len) == 0).all()])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.out, index=False)
    err = df["error"].notna().mean()
    print(f"\nSaved {len(df)} rows -> {args.out} ({time.perf_counter()-t0:.0f}s, errors {err:.1%})")
    if err:
        print(df.loc[df["error"].notna(), "error"].value_counts().head(3).to_string())
    ok = df[df["error"].isna()]
    print(aggregate(ok).to_string())
    mean, sd = overall(ok)
    print(f"Overall: {mean:.2%} ± {sd:.4f}")


if __name__ == "__main__":
    main()
