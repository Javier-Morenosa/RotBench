"""Experiment 2 — grid A/B/C/D choice with a local vision LLM (default
qwen2.5vl:7b on an M1 Max) served by a local Ollama daemon.

Same dataset, same metric, same grid construction as the cloud pipeline —
only the decision model changes.

Runs: N images x 4 hidden rotations x R runs.
"""

from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

import pandas as pd
from tqdm.auto import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from common import GT_ANGLES, aggregate, get_images, overall  # noqa: E402

from rotbench.pipeline.local_rotation_pipeline import LocalResult, LocalVLMPipeline  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="qwen2.5vl:7b")
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--n-images", type=int, default=50)
    p.add_argument("--workers", type=int, default=1,
                   help="local inference is serial; >1 hangs against the local Ollama queue")
    p.add_argument("--dataset", default="tianyin/RotBench")
    p.add_argument("--base-url", default="http://localhost:11434")
    p.add_argument("--upscale", type=float, default=1.0,
                   help="resize factor applied to the source image before building the grid")
    p.add_argument("--out", type=Path, default=Path("results/exp2_grid_local.parquet"))
    args = p.parse_args()

    images = get_images(args.dataset, n=args.n_images)
    print(f"{len(images)} images x {len(GT_ANGLES)} rotations x {args.runs} runs = "
          f"{len(images) * len(GT_ANGLES) * args.runs} requests (upscale={args.upscale})")

    pipeline = LocalVLMPipeline(model=args.model, base_url=args.base_url, upscale=args.upscale)
    results: list[LocalResult] = []
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {}
        for run in range(args.runs):
            for ex in images:
                for gt in GT_ANGLES:
                    fut = pool.submit(pipeline.run_one, ex["image"], gt, ex["image_name"])
                    futures[fut] = (run, ex["image_name"], gt)
        for fut in tqdm(as_completed(futures), total=len(futures)):
            run, name, gt = futures[fut]
            r = fut.result()
            r.image_name, r.gt = name, gt
            results.append((run, r))

    df = pd.DataFrame(
        {**asdict(r), "run": run} for run, r in results
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.out, index=False)
    err = df["error"].notna().mean()
    print(f"\nSaved {len(df)} rows -> {args.out} ({time.perf_counter() - t0:.0f}s, error rate {err:.1%})")
    if (df["error"].notna()).any():
        print(df.loc[df["error"].notna(), "error"].value_counts().head().to_string())
    print(aggregate(df[df["error"].isna()]).to_string())
    mean, sd = overall(df[df["error"].isna()])
    print(f"Overall: {mean:.2%} ± {sd:.4f}")


if __name__ == "__main__":
    main()
