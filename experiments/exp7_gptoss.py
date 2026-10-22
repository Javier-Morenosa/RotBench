"""Experiment 7 — gpt-oss:120b cloud, direct and grid, via the standard chat API.

gpt-oss models are NOT System One decision models, so we use the plain chat
endpoint with images and parse the reply text.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import re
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

from rotbench.pipeline.grid import build_grid, make_choice_mapping, rotate_image, ChoiceMapping  # noqa: E402

GPTOSS_URL = "https://ollama.com/v1/chat/completions"


def load_key() -> str:
    key = os.environ.get("OLLAMA_API_KEY", "").strip()
    if not key:
        p = Path.home() / ".ollama_api_key"
        if p.is_file():
            key = p.read_text().strip()
    assert key, "no OLLAMA_API_KEY"
    return key


def chat_image(*, model: str, question: str, image_b64: str, api_key: str, timeout: int = 120) -> dict:
    payload = {
        "model": model,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": question},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}},
            ],
        }],
        "temperature": 0.0,
    }
    req = urllib.request.Request(
        GPTOSS_URL,
        data=json.dumps(payload).encode(),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


def encode(pil_img) -> str:
    buf = io.BytesIO()
    pil_img.convert("RGB").save(buf, format="JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode()


def parse_single_letter(text: str) -> str | None:
    if not text:
        return None
    found = re.findall(r"\b([ABCD])\b", text.upper())
    unique = list(dict.fromkeys(found))
    return unique[0] if len(unique) == 1 else None


def parse_angle(text: str) -> int | None:
    if not text:
        return None
    found = re.findall(r"\b(0|90|180|270)\b", text)
    unique = list(dict.fromkeys(int(x) for x in found))
    return unique[0] if len(unique) == 1 else None


DIRECT_PROMPT = (
    "This image has been rotated counter-clockwise by one of these angles: 0, 90, 180 or 270 degrees.\n"
    "By how many degrees (counter-clockwise) has this image been rotated? "
    "Reply with exactly one number: 0, 90, 180 or 270."
)
GRID_PROMPT = (
    "An input image was rotated counter-clockwise by a hidden angle in {0, 90, 180, 270}. "
    "The attached composite shows the result under four candidate corrections, labelled A-D.\n"
    "Which panel (A, B, C or D) shows the image corrected back to its upright, right-side-up orientation? "
    "Reply with exactly one letter."
)


@dataclass
class Row:
    image_name: str
    run: int
    gt: int
    mode: str           # "direct" or "grid"
    pred: str | None     # the letter (grid) or angle string (direct)
    predicted_angle: int | None
    correct: bool
    raw_text: str
    error: str | None = None


def run_one(image, gt, run, mode, model, api_key) -> Row:
    rotated = rotate_image(image, gt)
    if mode == "direct":
        prompt = DIRECT_PROMPT
        reply = chat_image(model=model, question=prompt, image_b64=encode(rotated), api_key=api_key)
        text = reply["choices"][0]["message"]["content"]
        ang = parse_angle(text)
        return Row(
            image_name="", run=run, gt=gt, mode=mode,
            pred=str(ang) if ang is not None else None,
            predicted_angle=ang, correct=(ang == gt) if ang is not None else False,
            raw_text=text, error=None if ang is not None else f"parsefail:{text[:80]!r}",
        )
    else:  # grid
        mapping = make_choice_mapping()
        grid = build_grid(rotated, mapping)
        expected_correction = (360 - gt) % 360
        correct_letter = mapping.letter_for(expected_correction)
        reply = chat_image(model=model, question=GRID_PROMPT, image_b64=encode(grid.image), api_key=api_key)
        text = reply["choices"][0]["message"]["content"]
        letter = parse_single_letter(text)
        pred_angle = mapping.angle_for(letter) if letter else None
        return Row(
            image_name="", run=run, gt=gt, mode=mode,
            pred=letter, predicted_angle=pred_angle,
            correct=(letter == correct_letter) if letter else False,
            raw_text=text, error=None if letter else f"parsefail:{text[:80]!r}",
        )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="gpt-oss:120b")
    p.add_argument("--mode", choices=["direct", "grid"], required=True)
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--n-images", type=int, default=50)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--dataset", default="tianyin/RotBench")
    p.add_argument("--split", default="small")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    key = load_key()
    images = get_images(args.dataset, split=args.split, n=args.n_images)
    print(f"{len(images)} imgs x 4 rot x {args.runs} runs [{args.mode}] = "
          f"{len(images)*4*args.runs} requests")

    rows: list[Row] = []
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {}
        for run in range(args.runs):
            for i, ex in enumerate(images):
                for gt in GT_ANGLES:
                    fut = pool.submit(run_one, ex["image"], gt, run, args.mode, args.model, key)
                    futures[fut] = (run, ex["image_name"], gt)
        for fut in tqdm(as_completed(futures), total=len(futures)):
            run, name, gt = futures[fut]
            try:
                r = fut.result()
                r.image_name, r.run, r.gt = name, run, gt
                rows.append(r)
            except Exception as exc:
                rows.append(Row(name, run, gt, args.mode, None, None, False, "", error=str(exc)))

    df = pd.DataFrame(asdict(r) for r in rows)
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
