# SnapUGC (981 videos): TRIBE v2 brain features vs baselines

981 videos, 5-fold cross-validation, shuffled K-fold over videos (no creator IDs). Baseline: `duration_s`, `title_n_words`, `has_description`.

![summary](run3_snapugc_ecr.png)

## Held-out performance (pooled out-of-fold, 95% bootstrap CIs)

Pre-registered primary comparison: **avg(baseline,brain) vs baseline** (docs/preregistration.md). `pairwise_acc` = share of video pairs ranked in the right order (0.5 = chance). `brain_compact` = only the `mean` and `hook` statistics of each brain signal; `avg(a,b)` = fixed 50/50 average of the two models' ranks (nothing fitted). Gains are paired (same bootstrap resamples). When present, the **confirmatory** rows exclude the videos used to choose this analysis (run 1) and are the ones that test it.

| subset | target | feature_set | spearman | 95% CI | pairwise_acc | pairwise 95% CI | gain_vs_baseline | gain 95% CI | P(gain>0) |
|---|---|---|---|---|---|---|---|---|---|
| all videos | ecr | baseline | 0.206 | [0.15, 0.27] | 0.569 | [0.55, 0.59] | 0.000 | [0.00, 0.00] | 0.000 |
| all videos | ecr | brain | 0.288 | [0.23, 0.35] | 0.597 | [0.58, 0.62] | 0.081 | [0.01, 0.15] | 0.980 |
| all videos | ecr | brain_compact | 0.306 | [0.25, 0.36] | 0.604 | [0.58, 0.62] | 0.100 | [0.03, 0.17] | 1.000 |
| all videos | ecr | baseline+brain | 0.327 | [0.27, 0.38] | 0.611 | [0.59, 0.63] | 0.121 | [0.06, 0.18] | 1.000 |
| all videos | ecr | baseline+brain_compact | 0.347 | [0.29, 0.40] | 0.619 | [0.60, 0.64] | 0.141 | [0.08, 0.20] | 1.000 |
| all videos | ecr | **avg(baseline,brain)** (primary) | 0.309 | [0.25, 0.37] | 0.605 | [0.58, 0.63] | 0.102 | [0.06, 0.14] | 1.000 |
| all videos | ecr | avg(baseline,brain_compact) | 0.320 | [0.26, 0.38] | 0.610 | [0.59, 0.63] | 0.113 | [0.07, 0.15] | 1.000 |
| confirmatory: 846 new videos | ecr | baseline | 0.179 | [0.12, 0.25] | 0.560 | [0.54, 0.58] | 0.000 | [0.00, 0.00] | 0.000 |
| confirmatory: 846 new videos | ecr | brain | 0.292 | [0.23, 0.36] | 0.599 | [0.58, 0.62] | 0.113 | [0.03, 0.19] | 1.000 |
| confirmatory: 846 new videos | ecr | brain_compact | 0.311 | [0.25, 0.38] | 0.607 | [0.59, 0.63] | 0.132 | [0.05, 0.21] | 1.000 |
| confirmatory: 846 new videos | ecr | baseline+brain | 0.330 | [0.27, 0.39] | 0.613 | [0.59, 0.64] | 0.151 | [0.09, 0.21] | 1.000 |
| confirmatory: 846 new videos | ecr | baseline+brain_compact | 0.348 | [0.29, 0.41] | 0.620 | [0.60, 0.64] | 0.169 | [0.10, 0.23] | 1.000 |
| confirmatory: 846 new videos | ecr | **avg(baseline,brain)** (primary) | 0.293 | [0.23, 0.36] | 0.600 | [0.58, 0.62] | 0.114 | [0.07, 0.16] | 1.000 |
| confirmatory: 846 new videos | ecr | avg(baseline,brain_compact) | 0.305 | [0.24, 0.37] | 0.605 | [0.58, 0.63] | 0.126 | [0.08, 0.17] | 1.000 |

### Per-fold detail

| target | feature_set | spearman_mean | spearman_std | r2_mean | spearman_gain_vs_baseline | folds_better_than_baseline |
|---|---|---|---|---|---|---|
| ecr | baseline | 0.216 | 0.035 | 0.042 | 0.000 | 0.000 |
| ecr | brain | 0.301 | 0.052 | 0.084 | 0.085 | 1.000 |
| ecr | brain_compact | 0.318 | 0.043 | 0.092 | 0.102 | 1.000 |
| ecr | baseline+brain | 0.338 | 0.061 | 0.109 | 0.122 | 1.000 |
| ecr | baseline+brain_compact | 0.358 | 0.057 | 0.119 | 0.142 | 1.000 |
| ecr | avg(baseline,brain) | 0.323 | 0.045 | nan | 0.107 | 1.000 |
| ecr | avg(baseline,brain_compact) | 0.335 | 0.044 | nan | 0.119 | 1.000 |

## Sensitivity checks (added after an independent review, 2026-11-30)

Not part of the pre-registered decision rule. They test whether the primary result survives a stricter significance test, other fold splits, a baseline that can model duration non-linearly, and the official-vs-mirror source of each video file. Intervals are paired bootstrap intervals like the primary ones, which ignore model-refitting variance and can be too narrow, especially in small subgroups; the permutation p-value is the strictest test here. See `neuroengage/sensitivity.py`.

| target | check | subset | value | range / 95% CI | p | n | note |
|---|---|---|---|---|---|---|---|
| ecr | permutation test: primary gain | 846 videos (confirmatory) | 0.114 |  | 0.0050 | 846 | 200 shuffles; null mean -0.065, null 95th pct -0.026 |
| ecr | repeated CV: primary gain | 846 videos (confirmatory) | 0.120 | [0.110, 0.131] |  | 846 | 10 fold seeds (lo/hi = min/max); positive in 10/10 |
| ecr | flexible-duration baseline: gain of avg(baseline_flex,brain) | 846 videos (confirmatory) | 0.122 | [0.080, 0.164] |  | 846 | baseline_flex Spearman 0.163; duration spline + log duration added to the baseline |
| ecr | mean target: official files | all videos | 0.467 |  |  | 385 |  |
| ecr | mean target: mirror files | all videos | 0.509 |  |  | 596 |  |
| ecr | target differs by source (Mann-Whitney) | all videos | 0.043 |  | 0.0249 | 981 | value = mirror mean - official mean |
| ecr | primary gain within official files | 846 videos (confirmatory), official only | 0.127 | [0.050, 0.203] |  | 250 |  |
| ecr | primary gain within mirror files | 846 videos (confirmatory), mirror only | 0.112 | [0.064, 0.162] |  | 596 |  |
| ecr | brain features predict source (AUC) | all videos | 0.547 |  |  | 981 | 0.5 = can't tell official from mirror files |
| ecr | baseline features predict source (AUC) | all videos | 0.627 |  |  | 981 | 0.5 = can't tell official from mirror files |

## Raw-feature baseline (exploratory, added 2026-11-24)

846 videos with saved raw features. `raw` = the features TRIBE itself is built on (V-JEPA 2 video, Wav2Vec-BERT audio, Llama 3.2 text: whole-video and first-5-s averages; dimensions audio: 4097, text: 12289, video: 5633), fed to a ridge model with strong regularisation. Gains are relative to `raw`: does TRIBE's predicted brain activity add anything beyond its own inputs? Not part of the pre-registered primary test.

![raw comparison](run3_raw_comparison.png)

| target | feature_set | spearman | 95% CI | pairwise_acc | pairwise 95% CI | gain_vs_raw | gain 95% CI | P(gain>0) |
|---|---|---|---|---|---|---|---|---|
| ecr | raw | 0.426 | [0.37, 0.49] | 0.648 | [0.63, 0.67] | 0.000 | [0.00, 0.00] | 0.000 |
| ecr | raw_audio | 0.357 | [0.29, 0.42] | 0.624 | [0.60, 0.65] | -0.069 | [-0.12, -0.02] | 0.010 |
| ecr | raw_text | 0.126 | [0.06, 0.20] | 0.540 | [0.52, 0.57] | -0.300 | [-0.37, -0.24] | 0.000 |
| ecr | raw_video | 0.473 | [0.42, 0.53] | 0.662 | [0.64, 0.68] | 0.047 | [-0.00, 0.10] | 0.970 |
| ecr | brain | 0.326 | [0.26, 0.39] | 0.610 | [0.59, 0.63] | -0.100 | [-0.16, -0.04] | 0.000 |
| ecr | baseline | 0.179 | [0.11, 0.25] | 0.560 | [0.54, 0.58] | -0.247 | [-0.33, -0.17] | 0.000 |
| ecr | avg(raw,brain) | 0.429 | [0.37, 0.49] | 0.648 | [0.63, 0.67] | 0.003 | [-0.03, 0.04] | 0.580 |

## Audio features (exploratory, added 2026-11-27)

840 videos (those with raw features too). `audio_descriptors` (13): loudness, silence, sound onsets, beat strength/tempo and brightness, focused on the first 5 s. `audio_tags` (27): AudioSet probabilities (speech, music, singing, rapping, laughter, sound effects, animals, silence) for the first 5 s, second by second for speech and music, and for the whole video, plus time to first speech. `audio_ast` adds AST's general-audio embedding (1536 numbers). Gains are relative to the metadata baseline. Not part of the pre-registered primary test.

![audio comparison](run3_audio_comparison.png)

| target | feature_set | spearman | 95% CI | pairwise_acc | pairwise 95% CI | gain_vs_baseline | gain 95% CI | P(gain>0) |
|---|---|---|---|---|---|---|---|---|
| ecr | baseline | 0.187 | [0.12, 0.25] | 0.562 | [0.54, 0.59] | 0.000 | [0.00, 0.00] | 0.000 |
| ecr | brain | 0.322 | [0.26, 0.38] | 0.608 | [0.59, 0.63] | 0.135 | [0.05, 0.22] | 1.000 |
| ecr | audio_descriptors | 0.131 | [0.06, 0.20] | 0.544 | [0.52, 0.57] | -0.056 | [-0.14, 0.03] | 0.120 |
| ecr | audio_tags | 0.157 | [0.09, 0.22] | 0.552 | [0.53, 0.57] | -0.029 | [-0.12, 0.06] | 0.260 |
| ecr | audio_interpretable | 0.218 | [0.15, 0.28] | 0.573 | [0.55, 0.59] | 0.032 | [-0.05, 0.12] | 0.770 |
| ecr | audio_ast | 0.389 | [0.33, 0.45] | 0.633 | [0.61, 0.65] | 0.203 | [0.12, 0.29] | 1.000 |
| ecr | brain+audio_interpretable | 0.338 | [0.28, 0.40] | 0.615 | [0.59, 0.64] | 0.151 | [0.07, 0.23] | 1.000 |
| ecr | baseline+audio_interpretable | 0.274 | [0.21, 0.34] | 0.593 | [0.57, 0.61] | 0.087 | [0.03, 0.15] | 1.000 |
| ecr | raw_audio (Wav2Vec-BERT) | 0.356 | [0.29, 0.42] | 0.624 | [0.60, 0.65] | 0.169 | [0.08, 0.25] | 1.000 |
| ecr | raw_video | 0.473 | [0.42, 0.52] | 0.663 | [0.64, 0.68] | 0.287 | [0.21, 0.37] | 1.000 |
| ecr | raw_video+audio_ast | 0.517 | [0.46, 0.57] | 0.679 | [0.66, 0.70] | 0.331 | [0.26, 0.41] | 1.000 |
| ecr | avg(raw_video,audio_ast) | 0.516 | [0.46, 0.56] | 0.680 | [0.66, 0.70] | 0.329 | [0.26, 0.41] | 1.000 |
| ecr | avg(brain,audio_ast) | 0.418 | [0.36, 0.48] | 0.644 | [0.62, 0.66] | 0.231 | [0.16, 0.31] | 1.000 |

## Largest standardized coefficients: ecr (baseline+brain ridge)

| feature | std_coef |
|---|---|
| title_n_words | 0.032 |
| valuation_mpfc__hook | -0.025 |
| valuation_mpfc__mean | -0.020 |
| valuation_mpfc__std | 0.020 |
| dorsal_attention__std | 0.019 |
| has_description | 0.018 |
| pattern_shift__hook | -0.018 |
| ventral_attention__peak_time_frac | 0.016 |
| ventral_attention__mean | 0.015 |
| face_body__peak_time_frac | -0.015 |
| default_mode__mean | 0.014 |
| ventral_attention__hook | 0.014 |
