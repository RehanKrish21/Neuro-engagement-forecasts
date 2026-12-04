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
- **How:** `notebooks/kaggle_snapugc_confirm.ipynb` (CPU only), which runs `neuroengage confirm-snapugc`. It refuses a model file whose SHA-256 differs, and any video in `neuroengage/data/snapugc_used_ids.txt` (all 1,500 videos of runs 1–4).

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
