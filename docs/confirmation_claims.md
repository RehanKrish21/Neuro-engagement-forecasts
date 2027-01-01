# Locked confirmation of the exploratory SnapUGC claims

Written 2026-12-03, **before any confirmation data exists**. Most findings after the pre-registered test (run 3) were exploratory: they were found by looking. This file freezes them, so they can be confirmed or refuted once on videos never used before.

## Frozen models

`analysis/robustness/frozen_models.joblib`, SHA-256 `de324ab9bb967c0d3a5a01e66f45f6058c3bcd1d799c05cd7cb48952cf75a4f3`, made by `analysis/robustness/freeze_models.py`.

- **Trained on:** all 1,331 SnapUGC run-4 videos with every feature, outcome ECR.
- **Models:** `metadata`, `scene_labels`, `clip_image`, `onscreen_text`, `title_meaning`, `audio_ast` and `brain`. Feature recipes are in the file.
- **Applied unchanged:** the confirmation applies these exact files to new videos. Nothing is refitted or tuned, so there is no cross-validation on the new data and no room for choices after seeing it.

## Confirmation data

- **New videos:** **600 new SnapUGC training videos**, none of them among the 1,500 in run 4's manifest (which includes every earlier run). They are sampled proportionally across ECR deciles with **seed 7**, downloaded through the same official-link-then-mirror route, and their features come from the same `recognition-extract` and `audio-extract` code.
- **Duration:** with no TRIBE run, length comes from the video file (`ffprobe`), not TRIBE's trimmed rows. The two differ by under a second.
- **Analysed once.** All claims are reported whatever they show.
- **How:** `notebooks/kaggle_snapugc_confirm.ipynb` (Stage A, CPU only), which runs `neuroengage confirm-snapugc`. It refuses a model file whose SHA-256 differs, and any video in `neuroengage/data/snapugc_used_ids.txt` (all 1,500 videos of runs 1–4).

## Claims and decision rules

Statistic: Spearman ρ between a frozen model's predictions and ECR on the new videos, with a 95% bootstrap CI (2,000 resamples, seed 0). Gains are paired.

**Tier A (no GPU needed)**

| # | Claim (from runs 3–4) | Confirmed if | Refuted if |
|---|---|---|---|
| A1 | What the video looks like (CLIP) predicts the hook better than metadata | gain of `clip_image` over `metadata` has CI > 0 | CI ≤ 0 |
| A2 | 33 readable scene labels beat metadata | gain of `scene_labels` over `metadata` has CI > 0 | CI ≤ 0 |
| A3 | Sound adds to vision | gain of `avg(clip_image, audio_ast)` over `clip_image` has CI > 0 | CI ≤ 0 |
| A4 | Words don't help: title meaning and on-screen text add nothing beyond metadata | neither `title_meaning` nor `onscreen_text` beats `metadata` (gain CI includes or is below 0) | either beats it with gain CI > 0 |
| A5 | The hook-anatomy directions (the 17 listed in `docs/preregistration_smpvideo.md`) hold for ECR | ≥ 13 of 17 in the predicted direction (one-sided sign test, p < 0.05) | ≤ 8 of 17 |

**Tier B (needs TRIBE on the new videos, so GPU)**

| # | Claim | Confirmed if | Refuted if |
|---|---|---|---|
| B1 | Predicted brain responses forecast the hook | `brain` ρ has CI > 0 | CI ≤ 0 |
| B2 | Brain adds to metadata (the pre-registered comparison) | gain of `avg(metadata, brain)` over `metadata` has CI > 0 | CI ≤ 0 |
| B3 | The AI image model beats the brain features | gain of `clip_image` over `brain` has CI > 0 | CI ≤ 0 |
| B4 | The real-fMRI reward readout goes *against* the hook | ρ(predicted NAcc, ECR) has CI < 0 (readout from `analysis/bold_moments/03_image_readout_to_snapugc.py`, unchanged) | CI ≥ 0 |

Anything between "confirmed" and "refuted" is reported as **inconclusive**.

## Already checked without new data (2026-12-03)

`analysis/robustness/`:
- **Creator fingerprinting:** not a concern. Holding out look-alike groups changes every feature set by ≤ 0.03.
- **Stratified sampling:** proportional, so correlations are not inflated.
- **Equal footing:** the same model for every set changes nothing, and matching CLIP to 98 dimensions moves it only from 0.52 to 0.51.

## Results, Tier A (2026-12-04)

595 of the 600 sampled videos had every feature. The frozen-model checksum was verified, and there was no overlap with earlier runs. Report: `docs/results/confirmation/confirmation_report.md`.

| Claim (from runs 3–4) | Verdict | On 595 fresh videos |
|---|---|---|
| CLIP image model beats metadata | ✅ **confirmed** | CLIP **0.54** vs metadata 0.13; gain +0.41 [0.32, 0.50] |
| 33 scene labels beat metadata | ✅ **confirmed** | 0.39; gain +0.26 [0.16, 0.36] |
| The hook directions (meme, text on screen, loud start, early silence…) hold | ✅ **confirmed** | **15 of 17** as predicted (sign test p = 0.001) |
| Sound adds to vision | ⚪ inconclusive | averaging in sound: −0.01 [−0.05, +0.02] |
| Words add nothing beyond metadata | ❌ **refuted** | title meaning +0.10 [0.02, 0.18]; on-screen text +0.08 [−0.03, 0.17] |

**Notes:**
- Metadata was weaker on this sample (0.13) than in runs 3–4 (0.18–0.22), which makes beating it easier. A4 is refuted by the rule as written; the substantive reading is that title meaning carries a modest signal (ρ = 0.23).
- AST alone scored 0.35 (0.40 in run 4).
- The two directions that failed, indoor scenes and dancing, were near zero (ρ = +0.02 each).
- Tier B (brain claims) awaits TRIBE runs on these videos.

## Tier B procedure (written 2026-12-28, before any Tier B data exists)

No TRIBE prediction for these videos exists yet, and B4 has not been computed. This section fixes how Tier B will be run, so that nothing is chosen after seeing it. The claims and decision rules above are unchanged.

- **Videos:** exactly the 595 Tier A videos. No new sample is drawn (`snapugc-download --only-ids snapugc-confirm`).
- **Metadata and CLIP predictions:** the ones Tier A published (`docs/results/confirmation/confirmation_predictions.csv`, copied into the package). B2 and B3 therefore compare the brain model against the same numbers as the Tier A table.
- **Brain model:** the frozen `brain` model, applied unchanged to the same 98 network features (first-5-s window).
- **TRIBE settings:** half precision (`fp16`), as for the 809 of run 4's 1,340 videos whose precision was recorded.
- **When B1–B3 are scored:** once, and only after TRIBE has been tried on every Tier A video.
  - A video counts as tried when it has a prediction, could not be downloaded again, or failed in TRIBE.
  - Until then the code computes no statistic (`confirm-snapugc-brain` only reports how many videos remain).
  - If fewer than 500 videos end up with predictions, Tier B is reported as not completed.
- **B4 needs no TRIBE run,** despite the table heading: the readout is applied to the videos' CLIP image embeddings, which Tier A already extracted. It is scored separately (`confirm-snapugc-nacc`), on every Tier A video with an embedding.
  - **Same readout:** it is refitted from the BOLD Moments clip embeddings with the original recipe (`fit_nacc_readout`). The refit must reproduce the held-out correlation recorded when it was first fitted (r = 0.192, within 0.002). If it does not, B4 is not scored.
- **Not a claim:** the same run also saves predictions from Meta's subcortical TRIBE checkpoint. Their correlations with ECR are reported as exploratory.
- **How:** `notebooks/kaggle_snapugc_confirm.ipynb`, Stage B. It needs about 17–20 GPU hours, so two sessions; predictions carry over between them.

## Results, Tier B

**B4, scored 2026-12-31: confirmed** ([report](results/confirmation/tier_b4_report.md), [per-video predictions](results/confirmation/tier_b4_predictions.csv)).

- ρ(predicted NAcc response, ECR) = **−0.288** [−0.360, −0.209] on all 595 Tier A videos. The whole interval is below 0. The exploratory value on the 1,340 run-4 videos was −0.27.
- The refitted readout reproduced the recorded held-out correlation (r = 0.19241916, difference 4e-9), so it is the same readout.
- Scored with `confirm-snapugc-nacc` on the CLIP embeddings Tier A extracted and the BOLD Moments clip embeddings. No TRIBE prediction was used.
- What it does not show: the readout predicts measured accumbens responses only weakly (held-out r = 0.19), and it reads the videos through CLIP embeddings. Nobody's brain was measured on these videos.

**B1–B3: not scored yet.** After the first GPU session (2026-12-31), 392 of the 595 videos have TRIBE predictions, 5 failed in TRIBE (its word-to-sentence matching step), and 198 are still to run. No statistic has been computed on the 392.

**Note, 2027-01-01 (before any B1–B3 statistic exists).** A second GPU session ran without the first session's predictions attached, so it started again from video 1 and predicted 372 videos, all of them among the first session's 392. It added no new video, and 198 are still to run.

- **Which copy is used:** for a video predicted twice, whichever copy the finishing session carries over. The two copies are practically the same: across the 372 videos' network time series the mean absolute difference is 0.00003 and the largest 0.0009, against typical values of 0.12 (half-precision arithmetic is not exactly repeatable).
- **Nothing was scored or compared with ECR** in either session.
- From version 0.19.2 the code stops a later session that finds no earlier predictions.
