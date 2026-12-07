"""Experiment 4 — angle aggregation over letter-permuted grids.

Qwen2.5vl-7b often selects panel D, confounding a letter/position prior
with panel content.  Aggregating over K random letter permutations tests
whether angle-normalized decisions are more accurate than a single grid.
Individual choices can remain biased; the aggregation mitigates their effect.

For each (image, gt, run): send the grid K times, once per permutation,
collect per-angle votes, and score with the angle that got the most votes.
"""

from __future__ import annotations

import argparse
import random
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
from tqdm.auto import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from common import GT_ANGLES, aggregate, get_images, overall  # noqa: E402

from rotbench.evaluation.metrics import ANGLE_GROUPS, majority_vote  # noqa: E402
from rotbench.pipeline.grid import (
    ChoiceMapping,
    build_grid,
    make_choice_mapping,
    rotate_image,
)  # noqa: E402
from rotbench.pipeline.local_ollama_client import chat, encode_pil, parse_choice_letter  # noqa: E402

LOCAL_QUESTION = (
    "An input image was rotated counter-clockwise by a hidden angle in "
    "{0, 90, 180, 270}. The attached composite shows the result under four "
    "candidate corrections, labelled A-D.\n\n"
    "Which panel (A, B, C or D) shows the image corrected back to its "
    "upright, right-side-up orientation? Reply with exactly one letter."
)

# Four distinct random mappings are sampled without replacement per row.
# They are not necessarily balanced: a letter need not host every angle once.
# The raw mappings are released so this design choice can be audited.
K_DEFAULT = 4


def permuted_mappings(rng: random.Random, k: int) -> list[dict[str, int]]:
    """K shuffled letter->angle mappings, all distinct if possible."""
    out, seen = [], set()
    while len(out) < k and len(seen) < 24:
        m = tuple(rng.sample(GT_ANGLES, 4))
        if m in seen:
            continue
        seen.add(m)
        out.append(dict(zip(("A", "B", "C", "D"), m)))
    return out


@dataclass
class VoteRow:
    image_name: str
    run: int
    gt: int
    votes: dict[int, int] = field(default_factory=dict)
    letters_picked: list[str | None] = field(default_factory=list)
    n_errors: int = 0


def query_one(image_b64: str, model: str, base_url: str) -> tuple[str | None, str, str | None]:
    """One grid request -> (letter, raw_text, error_str_or_None)."""
    try:
        r = chat(model=model, prompt=LOCAL_QUESTION, images=[image_b64], base_url=base_url)
        text = r.get("message", {}).get("content", "")
        return parse_choice_letter(text), text, None
    except Exception as exc:  # noqa: BLE001
        return None, "", str(exc)


def query_one_result(result):
    """Backwards-compat shim: older call returned (letter, text); new returns (letter, text, error)."""
    if len(result) == 3:
        return result
    letter, text = result
    return letter, text, None


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="qwen2.5vl:7b")
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--n-images", type=int, default=50)
    p.add_argument("--k", type=int, default=K_DEFAULT, help="permutations per (image, gt, run)")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--dataset", default="tianyin/RotBench")
    p.add_argument("--base-url", default="http://localhost:11434")
    p.add_argument("--upscale", type=float, default=1.0,
                   help="resize factor applied to the rotated image before building the grid")
    p.add_argument("--out", type=Path, default=Path("results/exp4_grid_qwen_voting.parquet"))
    args = p.parse_args()

    images = get_images(args.dataset, n=args.n_images)
    n_req = len(images) * len(GT_ANGLES) * args.runs * args.k
    print(f"{len(images)} images x {len(GT_ANGLES)} rot x {args.runs} runs x {args.k} perm = {n_req} requests")

    rng_per_row = random.Random(0)
    rows: list[VoteRow] = []
    t0 = time.perf_counter()

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {}
        meta: dict = {}
        for run in range(args.runs):
            for i, ex in enumerate(images):
                for gt in GT_ANGLES:
                    rotated = rotate_image(ex["image"], gt)
                    if args.upscale != 1.0:
                        w, h = rotated.size
                        from PIL import Image as _I
                        rotated = rotated.resize((int(w*args.upscale), int(h*args.upscale)), _I.LANCZOS)
                    # one rng per (run, image, gt) for reproducibility across restarts
                    local_rng = random.Random(run * 1_000_000 + i * 100 + gt)
                    mappings = permuted_mappings(local_rng, args.k)
                    expected_correction = (360 - gt) % 360
                    grid_images = [
                        encode_pil(build_grid(rotated, ChoiceMapping(mapping=m)).image)
                        for m in mappings
                    ]
                    for perm_idx, (m, b64) in enumerate(zip(mappings, grid_images)):
                        future = pool.submit(query_one, b64, args.model, args.base_url)
                        futures[future] = (run, ex["image_name"], gt, perm_idx, m, expected_correction)
                        meta[(run, ex["image_name"], gt)] = None  # presence marker

        # Collect raw responses in completion order; the checkpoint is only for
        # resuming interrupted runs.
        from collections import defaultdict
        raw_rows: list[dict] = []
        for fut in tqdm(as_completed(futures), total=len(futures)):
            run, name, gt, perm_idx, mapping, expected_correction = futures[fut]
            letter, raw_text, error = query_one_result(fut.result())
            raw_rows.append({
                "run": run, "image_name": name, "gt": gt, "perm_idx": perm_idx,
                "letter": letter or "", "mapping": mapping, "raw_text": raw_text, "error": error,
            })
            if len(raw_rows) % 100 == 0:
                ckpt = args.out.with_suffix(".raw_partial.parquet")
                pd.DataFrame(raw_rows).to_parquet(ckpt, index=False)

        # Aggregate in a fixed permutation order so tie-breaking does not
        # depend on network completion order.
        raw_rows.sort(key=lambda r: (r["run"], r["image_name"], r["gt"], r["perm_idx"]))
        votes: dict[tuple, VoteRow] = defaultdict(lambda: VoteRow("", 0, 0))
        for r in raw_rows:
            key = (r["run"], r["image_name"], r["gt"])
            row = votes[key]
            row.image_name, row.run, row.gt = key[1], key[0], key[2]
            letter = r["letter"] or None
            row.letters_picked.append(letter)
            if letter is None or letter not in r["mapping"]:
                row.n_errors += 1
                continue
            angle = r["mapping"][letter]
            row.votes[angle] = row.votes.get(angle, 0) + 1

        final_rows = []
        for (run, name, gt), row in votes.items():
            expected_correction = (360 - gt) % 360
            top = majority_vote(row.votes)
            correct = top == expected_correction
            correct_soft = (
                top is not None
                and ANGLE_GROUPS[top] == ANGLE_GROUPS[expected_correction]
            )
            final_rows.append({
                "run": run, "image_name": name, "gt": gt,
                "predicted_angle": top, "correct": correct, "correct_soft": correct_soft,
                "votes": {str(k): v for k, v in row.votes.items()},
                "letters": ["" if L is None else L for L in row.letters_picked],
                "n_errors": row.n_errors,
            })

    args.out.parent.mkdir(parents=True, exist_ok=True)
    raw_out = args.out.with_name(args.out.stem + "_raw.parquet")
    pd.DataFrame(raw_rows).to_parquet(raw_out, index=False)
    df = pd.DataFrame(final_rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.out, index=False)
    elapsed = time.perf_counter() - t0
    print(f"\nSaved {len(df)} rows ({args.k * len(df)} raw requests) -> {args.out} ({elapsed:.0f}s)")
    print(aggregate(df).to_string())
    mean, sd = overall(df)
    print(f"Overall (voting): {mean:.2%} ± {sd:.4f}")
    soft = df.groupby("run")["correct_soft"].mean()
    print(f"Soft (voting):    {soft.mean():.2%} ± {soft.std(ddof=1):.4f}")


if __name__ == "__main__":
    main()
