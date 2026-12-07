"""Fill failed Exp8 grid-layout rows without repeating successful requests.

The failed rows already contain their seeded option mapping.  The resume checks
that the mapping reconstructed from (run, image index, gt) is identical before
issuing another request, so the completed file remains exactly reproducible.
"""

from __future__ import annotations

import argparse
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

import pandas as pd
from tqdm.auto import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import get_images  # noqa: E402
from exp8_layout_ablation import run_one  # noqa: E402
from rotbench.pipeline.grid import make_choice_mapping  # noqa: E402
from rotbench.pipeline.ollama_client import load_api_key  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    parser.add_argument("--layout", choices=["2x2", "1x4"], required=True)
    parser.add_argument("--model", default="clef")
    parser.add_argument("--dataset", default="tianyin/RotBench")
    parser.add_argument("--split", default="small")
    parser.add_argument("--n-images", type=int, default=50)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--attempts", type=int, default=3)
    args = parser.parse_args()

    df = pd.read_parquet(args.path)
    failed = df.index[df["error"].notna()].tolist()
    if not failed:
        print("No failed rows; nothing to resume.")
        return

    images = get_images(args.dataset, split=args.split, n=args.n_images)
    by_name = {ex["image_name"]: (i, ex["image"]) for i, ex in enumerate(images)}
    key = load_api_key()
    print(f"Resuming {len(failed)} failed rows with {args.workers} workers")

    def fill(index: int):
        row = df.loc[index]
        run, gt, name = int(row["run"]), int(row["gt"]), row["image_name"]
        i, image = by_name[name]
        seed = run * 10_000 + i * 4 + gt
        expected_mapping = make_choice_mapping(random.Random(seed)).mapping
        if dict(row["mapping"]) != expected_mapping:
            raise RuntimeError(f"mapping mismatch for row {index}: {name} run={run} gt={gt}")
        result = None
        for attempt in range(args.attempts):
            result = run_one(image, gt, run, args.layout, args.model, key, seed)
            if result.error is None:
                break
            time.sleep(5 * (3 ** attempt))
        return index, result

    completed = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(fill, index) for index in failed]
        for future in tqdm(as_completed(futures), total=len(futures)):
            index, result = future.result()
            values = asdict(result)
            values.update(image_name=df.at[index, "image_name"],
                          run=int(df.at[index, "run"]), gt=int(df.at[index, "gt"]))
            for column, value in values.items():
                df.at[index, column] = value
            completed += result.error is None

    df.to_parquet(args.path, index=False)
    remaining = int(df["error"].notna().sum())
    print(f"Filled {completed}/{len(failed)} rows; remaining errors={remaining}")
    if remaining:
        raise SystemExit(1)


if __name__ == "__main__":
    main()