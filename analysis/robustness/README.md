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

## 3. Locked confirmation of the exploratory claims (set up, not yet run)

The exploratory models were **frozen before any confirmation data exists**: `frozen_models.joblib`, SHA-256 in `frozen_models.sha256`, made by `freeze_models.py`. The claims and decision rules are in [docs/confirmation_claims.md](../../docs/confirmation_claims.md). They will be applied, unchanged, to 600 SnapUGC videos never used before (Tier A needs no GPU), and the SMP-Video replication covers a second platform.

## 4. Are the model comparisons on equal footing? Yes.

`equal_footing.py`, 1,331 videos, pooled out-of-fold Spearman with ECR:

| Variant | baseline (3) | brain (98) | scene labels (33) | CLIP image (1,057) | AST audio (1,536) |
|---|---|---|---|---|---|
| As reported | 0.22 | 0.29 | 0.36 | 0.52 | 0.41 |
| Same ridge, same wide alpha grid for every set | 0.22 | 0.29 | 0.36 | 0.52 | 0.41 |
| Dimension-matched (98 principal components, fitted inside training folds) | 0.22 | 0.29 | 0.36 | 0.51 | 0.40 |

**The gap between the AI features and the brain features is not about model choice or feature count.**

**Still open, ready to run (2026-12-26):** a vertex-level TRIBE set, using all 20,484 predicted points rather than my 98-number network summary. It would show whether the summary or TRIBE itself loses the information.
- **How:** [`notebooks/kaggle_snapugc_vertex.ipynb`](../../notebooks/kaggle_snapugc_vertex.ipynb) re-reads the saved predictions on a Kaggle CPU session (about 15 minutes, no GPU). `neuroengage vertex-features` keeps each vertex's whole-video mean and first-5-s mean; `train-scores --vertex-from` compares 14 networks, 360 areas and 20,484 vertices, and all of them against TRIBE's raw inputs.
- **Reading, fixed before the run:** vertex rows about equal to the 98-number set mean the summary is not the bottleneck. Clearly higher means it was. A higher vertex score would still not show brain-specific information, because TRIBE's last layer is linear and thousands of vertices can re-express its internal features.
- **No result yet.**

## 5. Does TRIBE reproduce real brain responses to short clips? In-sample only; still open.

TRIBE v2 was run on the 102 BOLD Moments test clips and compared with 10 people's real cortical responses. Where the cortex responds reliably, it reaches about **60% of the noise ceiling** (median r 0.42 with sound, 0.47 muted), and it picks the right clip out of 101 **17–22% of the time (chance 1%)**.

**Correction (2026-12-22): this is not an independent test.** TRIBE v2 was trained on BOLD Moments itself (`Lahner2024Bold` in its released config), and its train/validation split is by scanner run, not by clip. About 90% of the runs went into training, and each test clip appears in most test runs, so TRIBE had almost certainly seen these clips together with these 10 people's responses to them. So this is an in-sample fit. It checks that the pipeline lines up, but it does not show that TRIBE generalises to new short clips, and it doesn't rule out that the brain features' modest showing for the hook is partly TRIBE being weaker on short social videos. This check stays **open** until it's repeated on data outside TRIBE's training set. Details: [analysis/bold_moments](../bold_moments/README.md#step-5-tribe-vs-real-responses-to-short-clips-an-in-sample-check-2026-12-05).
