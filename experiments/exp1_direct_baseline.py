"""Experiment 1 — direct 4-way rotation identification with the *same* cloud
model used by the grid pipeline (clef). This is the honest control: model
fixed, only the task format changes (single image, choose angle 0/90/180/270).

Runs: N images x 4 hidden rotations x R runs.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd
from tqdm.auto import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from common import GT_ANGLES, aggregate, get_images, overall  # noqa: E402

from rotbench.pipeline.ollama_client import encode_image, system_one  # noqa: E402

DIRECT_STATE = (
    "This image has been rotated counter-clockwise by one of these angles: "
    "0, 90, 180 or 270 degrees."
)
DIRECT_QUESTION = {
    "type": "choice",
    "instructions": "By how many degrees (counter-clockwise) has this image been rotated?",
    "criteria": {
        "0": "The image is upright, right-side up.",
        "90": "The image was rotated 90 degrees counter-clockwise.",
        "180": "The image is upside-down.",
        "270": "The image was rotated 90 degrees clockwise (270 counter-clockwise).",
    },
}


@dataclass
class DirectResult:
    image_name: str
    run: int
    gt: int
    pred: int | None
    correct: bool
    confidence: float
    input_tokens: int
    output_tokens: int
    error: str | None = None


def evaluate_one(image_b64: str, gt_angle: int, model: str, api_key: str | None, base_url: str) -> DirectResult:
    response = system_one(
        model=model,
        state=DIRECT_STATE,
        questions={"rotation": DIRECT_QUESTION},
        images=[image_b64],
        api_key=api_key,
        base_url=base_url,
    )
    answer = response["answers"]["rotation"]
    pred = int(answer["choice"])
    usage = response.get("usage", {})
    return DirectResult(
        image_name="", run=-1, gt=gt_angle, pred=pred,
        correct=pred == gt_angle,
        confidence=float(answer.get("confidence", 0.0)),
        input_tokens=int(usage.get("input_tokens", 0)),
        output_tokens=int(usage.get("output_tokens", 0)),
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="clef")
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--n-images", type=int, default=50)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--dataset", default="tianyin/RotBench")
    p.add_argument("--split", default="small", help="small=50 imgs, large=300 imgs")
    p.add_argument("--out", type=Path, default=Path("results/exp1_direct.parquet"))
    args = p.parse_args()

    images = get_images(args.dataset, split=args.split, n=args.n_images)
    print(f"{len(images)} images x {len(GT_ANGLES)} rotations x {args.runs} runs = "
          f"{len(images) * len(GT_ANGLES) * args.runs} requests")

    results: list[DirectResult] = []
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {}
        for run in range(args.runs):
            for i, ex in enumerate(images):
                for gt in GT_ANGLES:
                    rotated = ex["image"].convert("RGB").rotate(gt, expand=True)
                    fut = pool.submit(
                        evaluate_one, encode_image(rotated), gt, args.model, None, "https://ollama.com"
                    )
                    futures[fut] = (run, ex["image_name"], gt)
        for fut in tqdm(as_completed(futures), total=len(futures)):
            run, name, gt = futures[fut]
            try:
                r = fut.result()
            except Exception as exc:
                r = DirectResult(name, run, gt, None, False, 0.0, 0, 0, error=str(exc))
            r.image_name, r.run = name, run
            results.append(r)

    df = pd.DataFrame(asdict(r) for r in results)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.out, index=False)
    print(f"\nSaved {len(df)} rows -> {args.out} ({time.perf_counter() - t0:.0f}s)")
    print(aggregate(df).to_string())
    mean, sd = overall(df)
    print(f"Overall: {mean:.2%} ± {sd:.4f}")


if __name__ == "__main__":
    main()
