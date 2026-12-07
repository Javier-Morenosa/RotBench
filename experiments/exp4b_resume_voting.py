"""Resume Exp4 from raw responses and recompute deterministic angle aggregation.

Strategy: rerun only the (run, image, gt, perm) tuples that never got a row
in the partial output, then recompute majority-vote scoring.
"""

from __future__ import annotations

import argparse
import random
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
from tqdm.auto import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from common import GT_ANGLES, aggregate, get_images, overall  # noqa: E402

from rotbench.evaluation.metrics import ANGLE_GROUPS, majority_vote  # noqa: E402
from rotbench.pipeline.grid import ChoiceMapping, build_grid, rotate_image  # noqa: E402
from rotbench.pipeline.local_ollama_client import chat, encode_pil, parse_choice_letter  # noqa: E402

LOCAL_QUESTION = (
    "An input image was rotated counter-clockwise by a hidden angle in "
    "{0, 90, 180, 270}. The attached composite shows the result under four "
    "candidate corrections, labelled A-D.\n\n"
    "Which panel (A, B, C or D) shows the image corrected back to its "
    "upright, right-side-up orientation? Reply with exactly one letter."
)


def permuted_mappings(rng: random.Random, k: int) -> list[dict[str, int]]:
    out, seen = [], set()
    while len(out) < k and len(seen) < 24:
        m = tuple(rng.sample(GT_ANGLES, 4))
        if m in seen:
            continue
        seen.add(m)
        out.append(dict(zip(("A", "B", "C", "D"), m)))
    return out


@dataclass
class RawRow:
    run: int
    image_name: str
    gt: int
    perm_idx: int
    letter: str | None
    mapping: dict[str, int]
    raw_text: str = ""
    error: str | None = None


def query_one(image_b64: str, model: str, base_url: str) -> tuple[str | None, str, str | None]:
    try:
        r = chat(model=model, prompt=LOCAL_QUESTION, images=[image_b64], base_url=base_url)
        text = r.get("message", {}).get("content", "")
        return parse_choice_letter(text), text, None
    except Exception as exc:  # noqa: BLE001
        return None, "", str(exc)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="qwen2.5vl:7b")
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--n-images", type=int, default=50)
    p.add_argument("--k", type=int, default=4)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--dataset", default="tianyin/RotBench")
    p.add_argument("--base-url", default="http://localhost:11434")
    p.add_argument("--upscale", type=float, default=1.0)
    p.add_argument("--raw-path", type=Path, required=True,
                   help="parquet with raw rows (the resume source)")
    p.add_argument("--out", type=Path, required=True,
                   help="NEW output parquet for merged raw rows (overwrites!)")
    args = p.parse_args()

    images = get_images(args.dataset, n=args.n_images)
    image_index = {ex["image_name"]: ex for ex in images}

    raw_path: Path = args.raw_path
    raw_df = pd.read_parquet(raw_path) if raw_path.exists() else pd.DataFrame(
        columns=["run", "image_name", "gt", "perm_idx", "letter", "mapping", "raw_text", "error"]
    )
    done = set(zip(raw_df["run"], raw_df["image_name"], raw_df["gt"], raw_df["perm_idx"]))
    print(f"resume: {len(done)} raw rows already present; looking for the rest...")

    jobs = []
    for run in range(args.runs):
        for i, ex in enumerate(images):
            for gt in GT_ANGLES:
                for perm_idx in range(args.k):
                    if (run, ex["image_name"], gt, perm_idx) in done:
                        continue
                    jobs.append((run, i, ex["image_name"], gt, perm_idx))
    print(f"pending: {len(jobs)} raw requests")

    new_rows: list[RawRow] = []
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {}
        for run, i, name, gt, perm_idx in jobs:
            ex = image_index[name]
            rotated = rotate_image(ex["image"], gt)
            if args.upscale != 1.0:
                w, h = rotated.size
                rotated = rotated.resize((int(w * args.upscale), int(h * args.upscale)))
            local_rng = random.Random(run * 1_000_000 + i * 100 + gt)
            mappings = permuted_mappings(local_rng, args.k)
            mapping = mappings[perm_idx]
            grid = build_grid(rotated, ChoiceMapping(mapping=mapping))
            b64 = encode_pil(grid.image)
            fut = pool.submit(query_one, b64, args.model, args.base_url)
            futures[fut] = (run, name, gt, perm_idx, mapping)

        for fut in tqdm(as_completed(futures), total=len(futures)):
            run, name, gt, perm_idx, mapping = futures[fut]
            letter, raw_text, error = fut.result()
            new_rows.append(RawRow(run, name, gt, perm_idx, letter, mapping, raw_text, error))

    new_df = pd.DataFrame([vars(r) for r in new_rows])
    combined = pd.concat([raw_df, new_df], ignore_index=True)
    # normalize types and use a stable order for deterministic tie-breaking
    combined["mapping"] = combined["mapping"].apply(lambda m: {str(k): int(v) for k, v in m.items()})
    combined = combined.sort_values(["run", "image_name", "gt", "perm_idx"]).reset_index(drop=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    combined.to_parquet(args.out, index=False)
    print(f"\nSaved {len(combined)} raw rows ({len(new_df)} new) -> {args.out} ({time.perf_counter()-t0:.0f}s)")

    # majority-vote scoring
    from collections import defaultdict
    votes: dict[tuple, dict] = defaultdict(lambda: {"votes": Counter(), "errors": 0, "letters": []})
    for _, r in combined.iterrows():
        key = (int(r["run"]), r["image_name"], int(r["gt"]))
        if r["letter"] and r["letter"] in r["mapping"]:
            votes[key]["votes"][r["mapping"][r["letter"]]] += 1
        else:
            votes[key]["errors"] += 1
        votes[key]["letters"].append(r["letter"] or "")

    final = []
    for (run, name, gt), v in votes.items():
        expected = (360 - gt) % 360
        top = majority_vote(v["votes"])
        correct = top == expected
        soft = top is not None and ANGLE_GROUPS[top] == ANGLE_GROUPS[expected]
        final.append({
            "run": run, "image_name": name, "gt": gt,
            "predicted_angle": top, "correct": correct, "correct_soft": soft,
            "votes": {str(k): int(v2) for k, v2 in v["votes"].items()},
            "letters": v["letters"], "n_errors": v["errors"],
        })
    df = pd.DataFrame(final)
    out_final = args.out.with_name(args.out.stem.replace("_raw", "") + ".parquet")
    df.to_parquet(out_final, index=False)
    print(f"Final (voting) rows -> {out_final}")
    print(aggregate(df).to_string())
    mean, sd = overall(df)
    print(f"Overall (voting): {mean:.2%} ± {sd:.4f}")
    soft = df.groupby("run")["correct_soft"].mean()
    print(f"Soft (voting):    {soft.mean():.2%} ± {soft.std(ddof=1):.4f}")


if __name__ == "__main__":
    main()
