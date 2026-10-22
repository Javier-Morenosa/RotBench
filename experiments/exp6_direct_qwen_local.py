"""Experiment 6 — direct 4-way rotation identification with the LOCAL qwen model.

Closes the transfer claim: instead of comparing *our* qwen-grid against the
*paper's* qwen zero-shot (different model), we compare against qwen running
locally on the same machine, same 4-way direct task without the A/B/C/D grid.

Runs: N images x 4 hidden rotations x R runs.
"""

from __future__ import annotations

import argparse
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd
from tqdm.auto import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from common import GT_ANGLES, aggregate, get_images, overall  # noqa: E402

from rotbench.pipeline.grid import rotate_image  # noqa: E402
from rotbench.pipeline.local_ollama_client import chat, encode_pil  # noqa: E402

DIRECT_STATE = (
    "This image has been rotated counter-clockwise by one of these angles: "
    "0, 90, 180 or 270 degrees."
)
DIRECT_QUESTION = (
    "By how many degrees (counter-clockwise) has this image been rotated? "
    "Reply with exactly one number: 0, 90, 180 or 270."
)


@dataclass
class DirectLocalResult:
    image_name: str
    run: int
    gt: int
    pred: int | None
    correct: bool
    prompt_eval_count: int
    eval_count: int
    raw_text: str
    error: str | None = None


def parse_angle(text: str) -> int | None:
    """Extract 0/90/180/270 from free text."""
    if not text:
        return None
    m = re.findall(r"\b(0|90|180|270)\b", text)
    unique = list(dict.fromkeys(int(x) for x in m))
    return unique[0] if len(unique) == 1 else None


def evaluate_one(image_b64: str, model: str, base_url: str) -> tuple[int | None, str, int, int]:
    """One direct request -> (pred_angle_or_None, raw_text, prompt_tokens, eval_tokens)."""
    response = chat(
        model=model,
        prompt=f"{DIRECT_STATE}\n\n{DIRECT_QUESTION}",
        images=[image_b64],
        base_url=base_url,
    )
    text = response.get("message", {}).get("content", "")
    return (
        parse_angle(text),
        text,
        int(response.get("prompt_eval_count", 0)),
        int(response.get("eval_count", 0)),
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="qwen2.5vl:7b")
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--n-images", type=int, default=50)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--dataset", default="tianyin/RotBench")
    p.add_argument("--base-url", default="http://localhost:11434")
    p.add_argument("--out", type=Path, default=Path("results/exp6_direct_qwen_local.parquet"))
    args = p.parse_args()

    images = get_images(args.dataset, n=args.n_images)
    print(f"{len(images)} images x {len(GT_ANGLES)} rotations x {args.runs} runs = "
          f"{len(images) * len(GT_ANGLES) * args.runs} requests")

    results: list[DirectLocalResult] = []
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {}
        for run in range(args.runs):
            for i, ex in enumerate(images):
                for gt in GT_ANGLES:
                    rotated = rotate_image(ex["image"], gt)
                    fut = pool.submit(
                        evaluate_one, encode_pil(rotated), args.model, args.base_url
                    )
                    futures[fut] = (run, ex["image_name"], gt)
        for fut in tqdm(as_completed(futures), total=len(futures)):
            run, name, gt = futures[fut]
            try:
                pred, raw_text, pt, et = fut.result()
                results.append(DirectLocalResult(
                    image_name=name, run=run, gt=gt,
                    pred=pred, correct=(pred == gt),
                    prompt_eval_count=pt, eval_count=et, raw_text=raw_text,
                    error=None if pred is not None else f"unparseable:{raw_text[:80]!r}",
                ))
            except Exception as exc:  # noqa: BLE001
                results.append(DirectLocalResult(
                    image_name=name, run=run, gt=gt, pred=None, correct=False,
                    prompt_eval_count=0, eval_count=0, raw_text="", error=str(exc),
                ))

    df = pd.DataFrame(asdict(r) for r in results)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.out, index=False)
    err = df["error"].notna().mean()
    elapsed = time.perf_counter() - t0
    print(f"\nSaved {len(df)} rows -> {args.out} ({elapsed:.0f}s, error rate {err:.1%})")
    if err:
        print(df.loc[df["error"].notna(), "error"].value_counts().head().to_string())
    ok = df[df["error"].isna()]
    print(aggregate(ok).to_string())
    mean, sd = overall(ok)
    print(f"Overall: {mean:.2%} ± {sd:.4f}")


if __name__ == "__main__":
    main()
