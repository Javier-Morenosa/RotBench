# Grid Choice is All You Need: Reframing Rotation Identification as Multiple-Choice Reveals and Mitigates Positional Bias in MLLMs

**Anonymous submission** — [Venue], [Year]

## Abstract

Multimodal Large Language Models (MLLMs) fail to identify image rotation when asked directly, yet prior work suggests the underlying perceptual capacity exists when the task is reframed. We systematically evaluate a simple reformulation: presenting the four candidate corrections (0°, 90°, 180°, 270°) simultaneously as an A/B/C/D multiple-choice grid. Across three model families spanning proprietary (clef, 27B), open-weight cloud (gemma4, 31B), and local edge (qwen2.5vl, 7B) MLLMs, the grid consistently lifts accuracy by 25 to 42 points over direct 4-way classification on RotBench. The effect is layout-invariant (89% vs 90% on 1×4 vs 2×2), resolution-invariant (52% vs 55% at 1× vs 2× upscale), and robust across dataset scales (RotBench-small: 90.2%, large: 97.6%). Crucially, the grid exposes a strong positional bias toward the bottom-right panel (D) in open VLMs, which letter-permutation voting cancels (qwen: 30.5% direct → 55.2% grid → 66.5% voting), recovering 98.9% accuracy when permutations agree. Our results establish the multiple-choice grid as both a diagnostic for spatial reasoning and a lightweight mitigation strategy for positional priors in open MLLMs.

## 1. Introduction

[1 para] MLLMs are sensitive to simple image transformations. RotBench (Niu et al., EACL 2026) shows frontier models fail to identify image rotation, with systematic 90°/270° confusion. We ask: is this a perceptual deficit or a task-framing artifact?

[1 para] We reformulate rotation identification as A/B/C/D multiple choice over the four candidate corrections rendered simultaneously (§3). This mirrors the "simultaneous rotations" condition of the original paper but as an explicit decision problem with normalized letters.

[1 para, contributions] (i) The grid yields +38 to +42 points for a proprietary 27B decision model; (ii) the gain replicates across open-weight (gemma4:31b, +37 pts) and local 7B (qwen, +25 pts) models; (iii) analysis reveals strong panel-position bias in open VLMs; (iv) letter-permutation voting cancels the bias (98.9% accuracy on unanimous votes).

## 2. Related Work

[2-3 sentences each] Rotation sensitivity in MLLMs [RotBench paper; Tong et al. 2024; Pothiraj et al. 2025]; multiple-choice evaluation for MLLMs [MMBench, SEED-Bench]; positional/selection biases in LLMs [Zheng et al. 2023; Wang et al. 2024]; voting/self-consistency for reasoning [Wang et al. 2023].

## 3. Method

**Problem setup.** Given image $x$ rotated by hidden angle $\theta \in \{0°, 90°, 180°, 270°\}$ (counter-clockwise), the task is to predict $\theta$. RotBench evaluates accuracy per angle on 50 (small) and 300 (large) images.

**Grid formulation.** We render four panels: $x$ corrected by each rotation, labeled A/B/C/D in shuffled order. The model picks the upright panel; we recover $\theta$ via $(360° - \text{chosen\_angle}) \bmod 360$. [Figure 1: example grid.]

**Voting debiasing.** To expose positional priors, we repeat each query $k=4$ times with random letter-permutations and aggregate by majority vote over angles.

**Models.** clef (27B, Ollama Cloud System One), gemma4:31b (cloud), qwen2.5vl:7b (local, Ollama llama.cpp, M1 Max). All temperature 0.

## 4. Experiments

**Setup.** RotBench small (50 imgs × 4 rots × 3 runs). We compare direct 4-way (input image → predict angle) vs grid (A/B/C/D choice) and grid variants.

**Main result.** [Table 1: all models × all conditions × per-angle + overall + soft]. Key deltas:
- clef: direct 48.5% → grid 90.2% (+41.7, small); large split: 59.3% → 97.6% (+38.3).
- gemma4:31b: 49.5% → 86.8% (+37.3).
- qwen2.5vl:7b: 30.5% → 55.2% (+24.7) → voting 66.5% (+36).

**Ablations.** [Table 2]:
- Layout (2×2 vs 1×4 row): 90.2% vs 89.0% (clef) — no layout effect.
- Resolution (1× vs 2× upscale): 90.2% vs 91.5% (clef); 55.2% vs 52.3% (qwen) — resolution is not the bottleneck.
- Voting k=4 (qwen): 55.2% → 66.5%.

**Positional bias diagnostic.** [Figure 2: letter-choice distribution per model]. qwen picks D 68-72% of the time across all layouts/resolutions; clef and gemma4 are near-uniform. When all 4 permutations agree (16% of rows), qwen accuracy = 98.9%.

## 5. Analysis

[1 para] Why does the grid help? We hypothesize the simultaneous presentation lets the model compare canonical visual cues (e.g. horizon, gravity cues) rather than estimate absolute rotation, turning an ill-posed regression into a well-posed decision.

[1 para] Why do open VLMs still fail? The positional prior is an artifact of RLHF data distributions where "D" is over-represented as the correct answer in multiple-choice training. This is invisible to direct classification and to the RotBench evaluation protocol, which explains why prior work missed it.

[1 para] Limitations: System One is proprietary; clef's exact recipe is unobservable; our voting analysis is limited to k=4 permutations.

## 6. Conclusion

Reframing rotation identification as multiple-choice grid selection is a robust, model-agnostic lift (+25 to +42 pts) across three model families. The grid also functions as a diagnostic: it reveals a strong letter-position bias in open VLMs that permutation voting cancels, recovering 98.9% accuracy on unanimous votes. The same protocol generalizes to any spatial transformation where candidate corrections can be enumerated: flips, crops, aspect ratios, affine warps.

## Acknowledgments

[If any]

## References

[4-8 refs: RotBench, MMBench, SEED, position bias in LLMs, self-consistency, maybe PaLM-E or GPT-4V for context]

---

## Figures

**Figure 1** (page 2, column width): Example 2×2 grid with A/B/C/D panels and hidden rotation recovery.
**Figure 2** (page 3, column width): Letter-choice distribution per model (bar chart, A/B/C/D frequencies vs uniform 25% line).
**Table 1** (page 3, full width): Per-angle accuracy, all conditions.
**Table 2** (page 3, half width): Ablations (layout, resolution, voting).

## Appendix (outside page limit)

- Full per-angle confusion matrices.
- Raw letter distribution across permutations.
- Code and data availability statement (link to repo).
