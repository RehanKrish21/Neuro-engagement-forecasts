# Preregistration: run 2 and later (SnapUGC, ECR)

**Written 2026-11-24, before any run-2 data were collected.** The git commit that adds this file is the timestamp. Any change after run 2 starts will be listed at the bottom with a date and a reason.

## Background
Run 1 (2026-11-23) analysed 135 SnapUGC training videos (see the README's *Results so far*). It was exploratory. Brain features alone predicted ECR on held-out videos (Spearman 0.29, 95% CI 0.13–0.44) about as well as metadata (0.35), and a single combined ridge model did not improve on the baseline. *After* seeing those results, a fixed 50/50 rank average of the baseline and brain models looked better (0.38 vs 0.35; gain CI −0.07 to +0.14). Because that comparison was chosen after looking at the data, it has to be tested on new videos.

## Question
Do TRIBE v2-predicted brain responses add predictive value for short-video hook retention **beyond simple metadata**?

## Data
- SnapUGC `train_data.csv`; outcome **ECR** (share of viewers who watch ≥ 5 s). NAWP is absent from this file.
- Videos: stratified sample over ECR (10 quantile bins, seed 0), from links that still download.
- Videos are accumulated across Kaggle runs until **at least 700 videos in total**, or **three more runs**, whichever comes first. The primary analysis is run **once**, at that point, and reported whatever it shows. Intermediate runs are reported as progress, without claims.
- TRIBE v2 checkpoint `facebook/tribev2`; precision fp32 unless the in-notebook check (all networks r ≥ 0.98 vs fp32, ≥ 1.3× faster) selects fp16. The precision used is reported.

## Models (fixed)
- `baseline`: ridge on `duration_s`, `title_n_words`, `has_description`.
- `brain`: ridge on all 98 network-summary features (10 networks + global + pattern shift + 2 composites; mean, std, hook (first 5 s), hook vs rest, slope, late vs early, peak time).
- `avg(baseline,brain)`: 50/50 average of the two models' ranks; nothing fitted.
- Secondary: `brain_compact` (mean + hook statistics only), `baseline+brain`, `baseline+brain_compact`, `avg(baseline,brain_compact)`.
- 5-fold shuffled cross-validation (seed 0); ridge alpha chosen internally by RidgeCV.

## Primary test
- **Comparison:** `avg(baseline,brain)` vs `baseline`.
- **Metric:** pooled out-of-fold Spearman with ECR. The gain is computed with a paired bootstrap over videos (2,000 resamples, seed 0).
- **Evaluated on confirmatory videos only:** videos **not** in run 1 (IDs in `src/neuroengage/data/snapugc_run1_ids.txt`). Models still train on all videos.
- **Decision rule:**
  - **Supported** if the 95% CI of the gain is entirely above 0.
  - **Not supported** if the CI is entirely ≤ 0.
  - **Inconclusive** otherwise. The estimate and CI are reported either way.

## Secondary (reported, not used for the main claim)
- Pairwise accuracy (share of video pairs ordered correctly; chance 0.5) with 95% CIs, for every model.
- `brain` vs `baseline` (does brain alone match or beat metadata?).
- The same metrics on all videos, including run 1.
- `brain_compact` and combined-model variants.

## Not changing after seeing data
The outcome, primary comparison, feature definitions, baseline columns, CV scheme, bootstrap settings and decision rule above.

## Deviations and additions
- **2026-11-24 (before run 2 started), exploratory addition, not a change to the primary test:** a *raw-feature baseline*. TRIBE's own input features (V-JEPA 2 video, Wav2Vec-BERT audio, Llama 3.2 text) are recorded during extraction and summarised as whole-video and first-5-s averages. They are fed to a ridge model with a wide regularisation grid (alpha 1 to 10^8), using the same 5-fold CV and bootstrap. Reported: `raw` vs `brain`, per-modality raw sets, and a 50/50 rank average of raw and brain. It covers only videos processed with v0.8.0+, so not run 1. It is labelled exploratory in every report.
- **2026-11-24 (before run 2 started), data source, not an analysis change:** about two-thirds of SnapUGC's official video links are dead, so video files for dead links are fetched from an unofficial Hugging Face copy of the SnapUGC videos (`tcm03/SnapUGC_0..3`, `tcm03/SnapUGC`), matched by SnapUGC video ID. Spot checks: 121,506 IDs, full-length videos (5 to 55 s), all 135 run-1 IDs present. ECR labels still come only from the official `train_data.csv`. This widens which videos can be sampled, which should *reduce* any bias from which links happened to survive. Each video's source (`ok` official, `ok_mirror` copy) is recorded in `_download_log.csv`.
- **2026-11-27 (before run 3 started), exploratory addition, not a change to the primary test:** *audio features* designed for music and sound, since TRIBE hears videos through a speech model. Interpretable descriptors (loudness and silence at the start, sound onset rate, beat strength and tempo, spectral brightness), plus AST (an AudioSet-trained audio model): second-by-second speech and music probabilities for the first 5 s, video-level class probabilities, time to first speech, and a 768-number embedding for the first 5 s and the whole video. Compared with the metadata baseline, brain features and TRIBE's raw inputs, using the same CV, ridge models and bootstrap. Labelled exploratory in every report.
- **2026-11-30 (before run 3 started), sensitivity checks after an independent code review, not a change to the primary test or its decision rule.** The review found no leakage or ID errors in the primary path. It did point out that the primary bootstrap treats out-of-fold predictions as fixed, so it ignores variance from refitting and from the fold split. In simulations with a baseline that predicts nothing, the 95% CI excluded 0 too often (CI above 0 in ~9% of null replicates instead of 2.5%). Our own simulations with a baseline as weak as run 2's (Spearman ≈ 0.04 to 0.26) found the opposite: CI above 0 in 0.7% and 0% of null replicates, because averaging with useless features *lowers* a baseline that has any signal. Either way, the primary result is now reported with:
  - a **residual-permutation p-value** (200 shuffles). The part of the brain features not explained by the baseline variables, including a spline of duration, is shuffled across videos and the brain model is refitted. The null hypothesis is that brain features carry nothing beyond the baseline variables;
  - the primary gain over **10 other fold seeds**;
  - the primary comparison against a **flexible baseline** (adds a duration spline and log duration), because brain-feature summaries can encode duration non-linearly;
  - **video source checks**: ECR by source (official link vs mirror), the primary gain within each source, and how well brain features predict the source. Run 2 saved the download log only to temporary disk, so it was lost, contrary to the note above. From run 3 the log is saved with each run (`download_log.csv`). Videos from runs 1 and 2 are re-downloaded in run 3 for audio features, so their recorded source is the source at re-download, a proxy for the original.

  Also from v0.11: the TRIBE precision is recorded in each prediction file and summarised in `run_info.json`. Runs 1 and 2 show as `unknown`: both used fp32 autocast with Llama 3.2 in float16 (low-memory mode), except possibly fp16 autocast in run 2, which the run log would show. A truncated prediction file can no longer crash the analysis. If one GPU process dies, the table is rebuilt from all saved predictions. Only the main run's predictions are carried over between runs, not the precision-check copies, which could previously replace up to 2 videos' predictions.

  Note on independence: about 400 of the confirmatory videos in the final analysis were already in the run-2 interim look. The final result is therefore not independent of the interim result.
- **2026-12-01 (after the final test, before run 4 started), exploratory additions.** The pre-registered test is closed: its result is run 3's (supported). Run 4 aims for 1,500 videos. The primary rows in later reports are **descriptive updates**, not a new test. Added, and labelled exploratory in every report:
  - *recognition features*, i.e. video content put into words, since TRIBE's language input covers only spoken words:
    - CLIP zero-shot probabilities for 16 plain-language scene descriptions (opening and whole video), plus how much the picture changes in the opening;
    - CLIP image embeddings;
    - on-screen text read by Tesseract OCR at 0.5, 2 and 4 s (word count, text area, how early text appears), plus a CLIP text embedding of what it says;
    - a CLIP text embedding of the title.
  - a *speech-only check*: models trained and tested only on videos with a speech transcript. It compares TRIBE's spoken-language features (Llama 3.2) and the predicted language-network features against the baseline, brain, raw audio and raw video features.

## Progress log
- **2026-11-25, run 2 (interim, 531 videos; 396 confirmatory):** primary comparison `avg(baseline,brain)` vs `baseline` on confirmatory videos: Spearman 0.219 vs 0.091, gain +0.128 [0.065, 0.189], P(gain > 0) = 1.00. The interval is entirely above 0, but the sample is below the pre-registered 700-video analysis point, so this is **interim**. The primary test will be run once more at ≥ 700 videos and reported whatever it shows. Files: `docs/results/run2_*`.
- **2026-12-01, run 3: final pre-registered analysis (981 videos; 846 confirmatory).** Primary comparison `avg(baseline,brain)` vs `baseline` on confirmatory videos: Spearman 0.293 vs 0.179, **gain +0.114 [0.07, 0.16]**, P(gain > 0) = 1.00. The CI lies entirely above 0, so by the decision rule the result is **supported**. Sensitivity checks (not part of the rule):
  - residual-permutation p = 0.005 (200 shuffles; null mean −0.065);
  - gain +0.110 to +0.131 over 10 other fold seeds (10/10 positive);
  - gain +0.122 [0.08, 0.16] against a flexible-duration baseline;
  - gain +0.127 [0.05, 0.20] on official-link files and +0.112 [0.06, 0.16] on mirror files. Mirror videos have slightly higher ECR (+0.04, Mann–Whitney p = 0.025). Brain features barely predict the source (AUC 0.55; metadata 0.63).

  On run 3's 450 new videos alone, which were not part of the interim look, the gain is +0.082 [0.02, 0.14]. It is smaller there because metadata scored higher on that batch (0.26 vs 0.09). Brain features scored 0.29 on both batches.

  Precision: run 3's in-notebook check selected fp16 (`fp16+text_fp16`, 450 videos); runs 1–2 are `unknown` (531 videos). Brain-feature performance is the same in both groups (ρ 0.29 vs 0.29).

  Exploratory: brain features do not beat TRIBE's raw inputs (raw 0.43, raw video 0.47; brain − raw = −0.10 [−0.16, −0.04]). The best predictor is raw video plus an AudioSet sound embedding (0.52). Files: `docs/results/run3_*`.
- **2026-12-02, run 4 (1,340 videos; 1,205 confirmatory; exploratory/descriptive).** Primary comparison, descriptive update: gain +0.103 [0.07, 0.14], permutation p = 0.005, 10/10 fold seeds positive, flexible-duration baseline +0.111 [0.07, 0.15]. Within official/mirror files: +0.114 / +0.099. Brain features predict the source slightly (AUC 0.59; metadata 0.62). On run 4's 359 new videos alone: +0.053 [−0.01, 0.11]. Per batch of new videos (runs 2, 3, 4): gain +0.16, +0.09, +0.05; metadata Spearman 0.10, 0.26, 0.24; brain 0.32, 0.31, 0.26 (`docs/results/run4_by_batch.csv`). Precision: `fp16+text_fp16` for runs 3–4 (809 videos), `unknown` for runs 1–2 (531).

  Exploratory recognition features (1,205 videos):
  - CLIP image embedding 0.51, V-JEPA 2 0.46, their rank average 0.53;
  - CLIP scene labels 0.34 (brain 0.29);
  - on-screen text 0.21–0.23, title meaning 0.18, spoken words 0.16 (metadata 0.21).

  Speech-only (842 videos): Llama text features 0.23 and language-network features 0.20, vs metadata 0.22, brain 0.34 and raw video 0.45.

  Post hoc (not planned): rank average of V-JEPA 2, CLIP and AST 0.56 [0.52, 0.60]; adding brain doesn't improve it. Files: `docs/results/run4_*`.
