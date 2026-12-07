"""Experiment 3 — grid A/B/C/D choice with the CLOUD decision model (clef),
but with the source image upscaled ×N before grid composition.

Controls for the native-vision-tokens hypothesis: qwen2.5vl:7b at grid 1x
gets only ~574 tokens for the whole composite (well below the 1024-2048
the Qwen team recommends); ×2 pushes the grid to ~1934 tokens. This script
tests whether clef benefits similarly from higher effective resolution,
which would strengthen the "resolution-limited" interpretation of the
clef-vs-qwen grid gap.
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

from rotbench.pipeline.rotation_pipeline import PipelineResult, RotationPipeline  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="clef")
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--run-offset", type=int, default=0,
                   help="first run index; useful for splitting a long run into resumable chunks")
    p.add_argument("--n-images", type=int, default=50)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--dataset", default="tianyin/RotBench")
    p.add_argument("--upscale", type=float, default=2.0)
    p.add_argument("--split", default="small")
    p.add_argument("--out", type=Path, default=Path("results/exp3_grid_clef_up2x.parquet"))
    args = p.parse_args()

    images = get_images(args.dataset, split=args.split, n=args.n_images)
    print(f"{len(images)} images x {len(GT_ANGLES)} rotations x {args.runs} runs = "
          f"{len(images) * len(GT_ANGLES) * args.runs} requests (upscale={args.upscale})")

    pipeline = RotationPipeline(model=args.model, upscale=args.upscale)
    results: list[tuple[int, PipelineResult]] = []
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {}
        for run in range(args.run_offset, args.run_offset + args.runs):
            for i, ex in enumerate(images):
                for gt in GT_ANGLES:
                    seed = run * 10_000 + i * 4 + gt
                    fut = pool.submit(pipeline.run_one, ex["image"], gt, ex["image_name"], seed=seed)
                    futures[fut] = (run, ex["image_name"], gt)
        for fut in tqdm(as_completed(futures), total=len(futures)):
            run, name, gt = futures[fut]
            r = fut.result()
            r.image_name, r.gt = name, gt
            results.append((run, r))

    df = pd.DataFrame({**asdict(r), "run": run} for run, r in results)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.out, index=False)
    err = df["error"].notna().mean()
    print(f"\nSaved {len(df)} rows -> {args.out} ({time.perf_counter() - t0:.0f}s, error rate {err:.1%})")
    if err:
        print(df.loc[df["error"].notna(), "error"].value_counts().head().to_string())
    ok = df[df["error"].isna()]
    print(aggregate(ok).to_string())
    mean, sd = overall(ok)
    print(f"Overall: {mean:.2%} ± {sd:.4f}")
    soft = ok.groupby("run")["correct_soft"].mean()
    print(f"Soft:    {soft.mean():.2%} ± {soft.std(ddof=1):.4f}")


if __name__ == "__main__":
    main()
