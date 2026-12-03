# Robustness checks on the SnapUGC results (2026-12-03)

A methodology audit listed the ways the headline results could be wrong. Each check below says what was tested and what it found.

## 1. Do high-dimensional features win by recognising creators? No.

SnapUGC has no creator IDs, so one creator's videos can be in both training and test folds. A model with thousands of features (CLIP, V-JEPA 2, AST) could then predict from "this is creator X's usual look" rather than from what the opening shows.

**How it was tested** (`fingerprint_check.py`, 1,331 videos from run 4):
- Look-alike videos (same room, face or template, so probably the same creator) were grouped by clustering their **CLIP image** or **AST audio** embeddings, at three strictness levels.
- Every feature set was re-scored with folds that hold out whole groups.

| Fold scheme (pooled out-of-fold Spearman with ECR) | baseline | brain | scene labels | CLIP image | AST audio |
|---|---|---|---|---|---|
| Random 5-fold (as reported) | 0.22 | 0.29 | 0.36 | 0.52 | 0.41 |
| Image look-alikes held out, strict (7% of videos grouped) | 0.22 | 0.27 | 0.34 | 0.51 | 0.40 |
| Image look-alikes held out, loose (84% grouped, 369 groups) | 0.21 | 0.27 | 0.35 | 0.51 | 0.39 |
| Audio look-alikes held out, loose (46% grouped) | 0.22 | 0.29 | 0.35 | 0.52 | 0.40 |

- **Every drop is at most 0.03, and similar for all feature sets.** CLIP doesn't lose more than the 98 brain features.
- **Near-duplicates are rare:** 0.8% of videos have a near-identical twin (cosine ≥ 0.95).
- **So "CLIP and V-JEPA 2 beat the brain features" is not a fingerprinting artefact.**
- **Limits:** creators who change their look between videos wouldn't be grouped. SMP-Video's creator-held-out folds cover that case.

## 2. Does stratified sampling inflate the correlations? No (this concern was mistaken).

The worry was that sampling evenly across ECR levels over-represents extreme videos and inflates correlations. But the sampler (`neuroengage.snapugc._stratified`) splits videos into **equal-size quantile bins** (deciles of the labelled set) and draws the same number from each. Every decile holds 10% of videos by definition, so this is **proportional** stratification: the sample keeps the population's ECR distribution, and stratifying only reduces sampling noise.

The real sampling distortion was run 1, which could only use videos whose links still worked. That is documented in the preregistration and was removed by the mirror from run 2 on.

## Still to do

- **3.** Locked confirmation of the exploratory claims on data not yet analysed. SnapUGC's public validation file has no labels, so this uses SMP-Video and fresh SnapUGC train videos.
- **4.** Equal-footing model comparison: the same model and tuning for every feature set, plus vertex-level TRIBE.
- **5.** TRIBE's accuracy on real brain responses to short clips (BOLD Moments).
