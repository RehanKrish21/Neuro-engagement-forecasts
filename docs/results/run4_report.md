# SnapUGC (1340 videos): TRIBE v2 brain features vs baselines

1340 videos, 5-fold cross-validation, shuffled K-fold over videos (no creator IDs). Baseline: `duration_s`, `title_n_words`, `has_description`.

![summary](run4_snapugc_ecr.png)

## Held-out performance (pooled out-of-fold, 95% bootstrap CIs)

Pre-registered primary comparison: **avg(baseline,brain) vs baseline** (docs/preregistration.md). `pairwise_acc` = share of video pairs ranked in the right order (0.5 = chance). `brain_compact` = only the `mean` and `hook` statistics of each brain signal; `avg(a,b)` = fixed 50/50 average of the two models' ranks (nothing fitted). Gains are paired (same bootstrap resamples). When present, the **confirmatory** rows exclude the videos used to choose this analysis (run 1) and are the ones that test it.

| subset | target | feature_set | spearman | 95% CI | pairwise_acc | pairwise 95% CI | gain_vs_baseline | gain 95% CI | P(gain>0) |
|---|---|---|---|---|---|---|---|---|---|
| all videos | ecr | baseline | 0.220 | [0.17, 0.27] | 0.574 | [0.56, 0.59] | 0.000 | [0.00, 0.00] | 0.000 |
| all videos | ecr | brain | 0.297 | [0.24, 0.34] | 0.601 | [0.58, 0.62] | 0.076 | [0.01, 0.14] | 0.990 |
| all videos | ecr | brain_compact | 0.308 | [0.25, 0.36] | 0.605 | [0.59, 0.62] | 0.088 | [0.03, 0.15] | 1.000 |
| all videos | ecr | baseline+brain | 0.337 | [0.29, 0.38] | 0.615 | [0.60, 0.63] | 0.117 | [0.07, 0.17] | 1.000 |
| all videos | ecr | baseline+brain_compact | 0.345 | [0.29, 0.39] | 0.618 | [0.60, 0.63] | 0.125 | [0.08, 0.17] | 1.000 |
| all videos | ecr | **avg(baseline,brain)** (primary) | 0.317 | [0.27, 0.36] | 0.608 | [0.59, 0.62] | 0.097 | [0.06, 0.13] | 1.000 |
| all videos | ecr | avg(baseline,brain_compact) | 0.323 | [0.27, 0.37] | 0.610 | [0.59, 0.63] | 0.103 | [0.07, 0.13] | 1.000 |
| confirmatory: 1205 new videos | ecr | baseline | 0.202 | [0.14, 0.26] | 0.567 | [0.55, 0.59] | 0.000 | [0.00, 0.00] | 0.000 |
| confirmatory: 1205 new videos | ecr | brain | 0.297 | [0.24, 0.35] | 0.601 | [0.58, 0.62] | 0.095 | [0.03, 0.16] | 1.000 |
| confirmatory: 1205 new videos | ecr | brain_compact | 0.307 | [0.25, 0.36] | 0.605 | [0.59, 0.62] | 0.105 | [0.04, 0.17] | 1.000 |
| confirmatory: 1205 new videos | ecr | baseline+brain | 0.336 | [0.28, 0.39] | 0.615 | [0.60, 0.63] | 0.134 | [0.08, 0.19] | 1.000 |
| confirmatory: 1205 new videos | ecr | baseline+brain_compact | 0.342 | [0.29, 0.40] | 0.617 | [0.60, 0.64] | 0.140 | [0.09, 0.19] | 1.000 |
| confirmatory: 1205 new videos | ecr | **avg(baseline,brain)** (primary) | 0.305 | [0.25, 0.36] | 0.604 | [0.58, 0.62] | 0.103 | [0.07, 0.14] | 1.000 |
| confirmatory: 1205 new videos | ecr | avg(baseline,brain_compact) | 0.310 | [0.25, 0.36] | 0.605 | [0.59, 0.62] | 0.108 | [0.07, 0.14] | 1.000 |

### Per-fold detail

| target | feature_set | spearman_mean | spearman_std | r2_mean | spearman_gain_vs_baseline | folds_better_than_baseline |
|---|---|---|---|---|---|---|
| ecr | baseline | 0.231 | 0.080 | 0.051 | 0.000 | 0.000 |
| ecr | brain | 0.305 | 0.054 | 0.095 | 0.074 | 1.000 |
| ecr | brain_compact | 0.316 | 0.048 | 0.100 | 0.086 | 1.000 |
| ecr | baseline+brain | 0.347 | 0.072 | 0.122 | 0.116 | 1.000 |
| ecr | baseline+brain_compact | 0.352 | 0.054 | 0.128 | 0.121 | 1.000 |
| ecr | avg(baseline,brain) | 0.327 | 0.080 | nan | 0.096 | 1.000 |
| ecr | avg(baseline,brain_compact) | 0.333 | 0.069 | nan | 0.102 | 1.000 |

## Sensitivity checks (added after an independent review, 2026-11-30)

Not part of the pre-registered decision rule. They test whether the primary result survives a stricter significance test, other fold splits, a baseline that can model duration non-linearly, and the official-vs-mirror source of each video file. Intervals are paired bootstrap intervals like the primary ones, which ignore model-refitting variance and can be too narrow, especially in small subgroups; the permutation p-value is the strictest test here. See `neuroengage/sensitivity.py`.

| target | check | subset | value | range / 95% CI | p | n | note |
|---|---|---|---|---|---|---|---|
| ecr | permutation test: primary gain | 1205 videos (confirmatory) | 0.103 |  | 0.0050 | 1205 | 200 shuffles; null mean -0.056, null 95th pct -0.027 |
| ecr | repeated CV: primary gain | 1205 videos (confirmatory) | 0.097 | [0.090, 0.107] |  | 1205 | 10 fold seeds (lo/hi = min/max); positive in 10/10 |
| ecr | flexible-duration baseline: gain of avg(baseline_flex,brain) | 1205 videos (confirmatory) | 0.111 | [0.074, 0.147] |  | 1205 | baseline_flex Spearman 0.189; duration spline + log duration added to the baseline |
| ecr | mean target: official files | all videos | 0.473 |  |  | 506 |  |
| ecr | mean target: mirror files | all videos | 0.506 |  |  | 834 |  |
| ecr | target differs by source (Mann-Whitney) | all videos | 0.033 |  | 0.0433 | 1340 | value = mirror mean - official mean |
| ecr | primary gain within official files | 1205 videos (confirmatory), official only | 0.114 | [0.058, 0.171] |  | 371 |  |
| ecr | primary gain within mirror files | 1205 videos (confirmatory), mirror only | 0.099 | [0.053, 0.143] |  | 834 |  |
| ecr | brain features predict source (AUC) | all videos | 0.589 |  |  | 1340 | 0.5 = can't tell official from mirror files |
| ecr | baseline features predict source (AUC) | all videos | 0.622 |  |  | 1340 | 0.5 = can't tell official from mirror files |

## Raw-feature baseline (exploratory, added 2026-11-24)

1205 videos with saved raw features. `raw` = the features TRIBE itself is built on (V-JEPA 2 video, Wav2Vec-BERT audio, Llama 3.2 text: whole-video and first-5-s averages; dimensions audio: 4097, text: 12289, video: 5633), fed to a ridge model with strong regularisation. Gains are relative to `raw`: does TRIBE's predicted brain activity add anything beyond its own inputs? Not part of the pre-registered primary test.

![raw comparison](run4_raw_comparison.png)

| target | feature_set | spearman | 95% CI | pairwise_acc | pairwise 95% CI | gain_vs_raw | gain 95% CI | P(gain>0) |
|---|---|---|---|---|---|---|---|---|
| ecr | raw | 0.429 | [0.38, 0.48] | 0.649 | [0.63, 0.67] | 0.000 | [0.00, 0.00] | 0.000 |
| ecr | raw_audio | 0.347 | [0.29, 0.40] | 0.619 | [0.60, 0.64] | -0.083 | [-0.12, -0.04] | 0.000 |
| ecr | raw_text | 0.161 | [0.10, 0.22] | 0.553 | [0.53, 0.57] | -0.268 | [-0.32, -0.21] | 0.000 |
| ecr | raw_video | 0.461 | [0.41, 0.50] | 0.658 | [0.64, 0.67] | 0.031 | [-0.01, 0.07] | 0.950 |
| ecr | brain | 0.293 | [0.24, 0.35] | 0.599 | [0.58, 0.62] | -0.136 | [-0.19, -0.08] | 0.000 |
| ecr | baseline | 0.211 | [0.15, 0.26] | 0.570 | [0.55, 0.59] | -0.218 | [-0.28, -0.15] | 0.000 |
| ecr | avg(raw,brain) | 0.409 | [0.36, 0.46] | 0.641 | [0.62, 0.66] | -0.020 | [-0.05, 0.01] | 0.080 |

## Audio features (exploratory, added 2026-11-27)

1197 videos (those with raw features too). `audio_descriptors` (13): loudness, silence, sound onsets, beat strength/tempo and brightness, focused on the first 5 s. `audio_tags` (27): AudioSet probabilities (speech, music, singing, rapping, laughter, sound effects, animals, silence) for the first 5 s, second by second for speech and music, and for the whole video, plus time to first speech. `audio_ast` adds AST's general-audio embedding (1536 numbers). Gains are relative to the metadata baseline. Not part of the pre-registered primary test.

![audio comparison](run4_audio_comparison.png)

| target | feature_set | spearman | 95% CI | pairwise_acc | pairwise 95% CI | gain_vs_baseline | gain 95% CI | P(gain>0) |
|---|---|---|---|---|---|---|---|---|
| ecr | baseline | 0.205 | [0.15, 0.26] | 0.569 | [0.55, 0.59] | 0.000 | [0.00, 0.00] | 0.000 |
| ecr | brain | 0.276 | [0.22, 0.33] | 0.593 | [0.57, 0.61] | 0.071 | [0.00, 0.14] | 0.980 |
| ecr | audio_descriptors | 0.156 | [0.10, 0.21] | 0.552 | [0.53, 0.57] | -0.049 | [-0.12, 0.02] | 0.090 |
| ecr | audio_tags | 0.200 | [0.14, 0.25] | 0.566 | [0.55, 0.58] | -0.006 | [-0.08, 0.07] | 0.450 |
| ecr | audio_interpretable | 0.263 | [0.21, 0.32] | 0.588 | [0.57, 0.61] | 0.057 | [-0.02, 0.13] | 0.940 |
| ecr | audio_ast | 0.402 | [0.35, 0.45] | 0.637 | [0.62, 0.65] | 0.197 | [0.13, 0.26] | 1.000 |
| ecr | brain+audio_interpretable | 0.324 | [0.27, 0.38] | 0.611 | [0.59, 0.63] | 0.119 | [0.05, 0.19] | 1.000 |
| ecr | baseline+audio_interpretable | 0.313 | [0.26, 0.36] | 0.606 | [0.59, 0.62] | 0.108 | [0.05, 0.16] | 1.000 |
| ecr | raw_audio (Wav2Vec-BERT) | 0.350 | [0.30, 0.40] | 0.619 | [0.60, 0.64] | 0.145 | [0.08, 0.21] | 1.000 |
| ecr | raw_video | 0.465 | [0.42, 0.51] | 0.660 | [0.64, 0.68] | 0.259 | [0.20, 0.32] | 1.000 |
| ecr | raw_video+audio_ast | 0.502 | [0.46, 0.54] | 0.674 | [0.66, 0.69] | 0.297 | [0.24, 0.36] | 1.000 |
| ecr | avg(raw_video,audio_ast) | 0.510 | [0.46, 0.55] | 0.677 | [0.66, 0.69] | 0.304 | [0.24, 0.36] | 1.000 |
| ecr | avg(brain,audio_ast) | 0.396 | [0.34, 0.44] | 0.635 | [0.62, 0.65] | 0.190 | [0.13, 0.26] | 1.000 |

## Recognition features: content put into words (exploratory, added 2026-12-01)

1205 videos (those with raw features too). `scene_labels` (33): CLIP zero-shot probabilities that the opening (first 5 s) and the whole video show each of 16 plain-language descriptions (face close-up, food, animal, text-heavy, ...), plus how much the picture changes in the opening. `onscreen_text` (6): Tesseract OCR at 0.5, 2 and 4 s: words, text area, how early text appears. `onscreen_text_meaning` adds a CLIP text embedding of what the text says; `title_meaning` embeds the title. `clip_image` = CLIP image embeddings + labels. Gains are relative to the metadata baseline. Not part of the pre-registered test.

![recognition comparison](run4_recognition_comparison.png)

| target | feature_set | spearman | 95% CI | pairwise_acc | pairwise 95% CI | gain_vs_baseline | gain 95% CI | P(gain>0) |
|---|---|---|---|---|---|---|---|---|
| ecr | baseline | 0.211 | [0.15, 0.26] | 0.570 | [0.55, 0.59] | 0.000 | [0.00, 0.00] | 0.000 |
| ecr | brain | 0.293 | [0.24, 0.35] | 0.599 | [0.58, 0.62] | 0.082 | [0.01, 0.15] | 0.990 |
| ecr | scene_labels | 0.342 | [0.29, 0.39] | 0.617 | [0.60, 0.63] | 0.131 | [0.06, 0.20] | 1.000 |
| ecr | onscreen_text | 0.207 | [0.15, 0.26] | 0.569 | [0.55, 0.59] | -0.004 | [-0.07, 0.06] | 0.470 |
| ecr | onscreen_text_meaning | 0.235 | [0.18, 0.29] | 0.579 | [0.56, 0.60] | 0.024 | [-0.04, 0.09] | 0.770 |
| ecr | title_meaning | 0.177 | [0.12, 0.23] | 0.561 | [0.54, 0.58] | -0.034 | [-0.09, 0.02] | 0.110 |
| ecr | recognition_interpretable | 0.357 | [0.30, 0.41] | 0.622 | [0.60, 0.64] | 0.146 | [0.08, 0.21] | 1.000 |
| ecr | brain+recognition_interpretable | 0.407 | [0.35, 0.45] | 0.640 | [0.62, 0.66] | 0.196 | [0.13, 0.26] | 1.000 |
| ecr | clip_image | 0.510 | [0.46, 0.55] | 0.678 | [0.66, 0.69] | 0.300 | [0.24, 0.36] | 1.000 |
| ecr | raw_video | 0.461 | [0.41, 0.50] | 0.658 | [0.64, 0.67] | 0.250 | [0.19, 0.31] | 1.000 |
| ecr | raw_video+clip_image | 0.522 | [0.48, 0.56] | 0.681 | [0.67, 0.70] | 0.311 | [0.25, 0.37] | 1.000 |
| ecr | raw_text (speech, Llama 3.2) | 0.161 | [0.10, 0.22] | 0.553 | [0.53, 0.57] | -0.049 | [-0.12, 0.02] | 0.090 |
| ecr | avg(raw_video,clip_image) | 0.533 | [0.49, 0.57] | 0.685 | [0.67, 0.70] | 0.322 | [0.26, 0.38] | 1.000 |

### Spoken language, on videos with speech only

842 of 1205 videos have a speech transcript (TRIBE's language input is empty for the rest, which dilutes language features in the full sample). Models are trained and tested on these videos only. `brain_language_network` = the predicted language-network features (7).

| target | feature_set | spearman | 95% CI | pairwise_acc | pairwise 95% CI | gain_vs_baseline | gain 95% CI | P(gain>0) |
|---|---|---|---|---|---|---|---|---|
| ecr | baseline | 0.217 | [0.15, 0.28] | 0.572 | [0.55, 0.59] | 0.000 | [0.00, 0.00] | 0.000 |
| ecr | brain | 0.342 | [0.28, 0.40] | 0.616 | [0.60, 0.64] | 0.124 | [0.04, 0.20] | 1.000 |
| ecr | brain_language_network | 0.197 | [0.13, 0.26] | 0.565 | [0.54, 0.59] | -0.021 | [-0.09, 0.05] | 0.300 |
| ecr | raw_text (speech, Llama 3.2) | 0.231 | [0.17, 0.30] | 0.577 | [0.56, 0.60] | 0.014 | [-0.06, 0.10] | 0.640 |
| ecr | raw_audio | 0.381 | [0.32, 0.44] | 0.631 | [0.61, 0.65] | 0.164 | [0.09, 0.24] | 1.000 |
| ecr | raw_video | 0.453 | [0.40, 0.51] | 0.655 | [0.63, 0.67] | 0.236 | [0.17, 0.31] | 1.000 |

## Largest standardized coefficients: ecr (baseline+brain ridge)

| feature | std_coef |
|---|---|
| title_n_words | 0.037 |
| valuation_mpfc__hook | -0.032 |
| ventral_attention__mean | 0.027 |
| duration_s | -0.024 |
| valuation_mpfc__std | 0.022 |
| pattern_shift__hook | -0.021 |
| face_body__mean | 0.021 |
| default_mode__mean | 0.020 |
| has_description | 0.020 |
| ventral_attention__hook | 0.019 |
| valuation_mpfc__mean | -0.018 |
| face_body__peak_time_frac | -0.018 |
