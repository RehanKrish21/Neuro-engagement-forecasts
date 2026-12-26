# Preregistration: second dataset (SMP-Video, TikTok popularity)

Written 2026-12-02, **before any SMP-Video video, feature or result was seen**. Only the dataset card and one example row of each metadata file had been read, to write the loader. Changes after this point go in the log at the end.

## Questions

1. **Brain (primary).** Does TRIBE v2's predicted brain response to the **first 10 seconds** of a TikTok video add predictive value for its **popularity** beyond a creator-aware metadata baseline, on **creators the model never saw**?
2. **Replication of the hook findings (secondary, confirmatory).** Do the associations found exploratorily on SnapUGC (run 4, `analysis/hook_anatomy`) point the same way for TikTok popularity?

## Data

- **SMP-Video** train split (Hugging Face `smpchallenge/SMP-Video`, SMP Challenge Community License): 4,000 labelled TikTok videos from 3,488 creators. The outcome is `popularity`, the dataset's log-scale engagement score.
- **Every model sees only the opening:** the first 10 s of each video (`neuroengage smp-fetch --seconds 10`).
- **Brain predictions:** TRIBE v2 at fp16 with Llama 3.2 in fp16 (the setting validated in SnapUGC runs 3–4). They run on a sample stratified across 10 popularity bins (seed 0); videos already processed are always kept. Content features (CLIP, OCR, AudioSet) run on all 4,000.
- **When the analysis runs:** the primary analysis is run once, when **at least 1,000** videos have brain predictions or after **three Kaggle runs**, whichever comes first, and reported whatever it shows. Earlier runs are reported as progress only.

## Models (fixed)

- `baseline`: ridge on (see the log below: total likes were removed on 2026-12-03 as target leakage):
  - the creator's log followers, log total likes, log video count and log following;
  - video length, number of hashtags, caption length, "original sound" vs a music track;
  - posting hour and weekday, video height, and English vs not.

  These are `neuroengage.smpvideo.BASELINE_COLS`.
- `brain`: ridge on the 98 network-summary features of the opening, the same definitions as SnapUGC (hook = first 5 s).
- `avg(baseline,brain)`: 50/50 average of the two models' ranks; nothing fitted.
- **Cross-validation:** 5-fold, **grouped by creator** (`uid`), so no creator appears in both training and test folds. Ridge alpha is chosen internally.

## Primary test

- **Comparison:** `avg(baseline,brain)` vs `baseline`.
- **Metric:** pooled out-of-fold Spearman with popularity. The gain uses a paired bootstrap over videos (2,000 resamples, seed 0).
- **Decision rule:**
  - **supported** if the 95% CI of the gain is entirely above 0;
  - **not supported** if it is entirely ≤ 0;
  - **inconclusive** otherwise.
- **Sensitivity (reported, not part of the rule):** residual-permutation p-value, 10 other fold seeds, and a flexible-duration baseline (`neuroengage.sensitivity`).

## Secondary: do the SnapUGC hook findings replicate?

Each feature of the opening is correlated (Spearman) with popularity across all labelled videos that have content features. The predicted direction is the sign found on SnapUGC.

| Predicted positive | Predicted negative |
|---|---|
| CLIP "a meme" | share of the first 2 s that is silent |
| share of opening frames with readable text | seconds until someone speaks |
| words on screen | CLIP "a close-up of a person's face" |
| CLIP "people playing sports" | CLIP "a dark night-time scene" |
| loudness of the first second | CLIP "a landscape or nature scene" |
| speech in the first 5 s | CLIP "food or cooking" |
| laughter in the first 5 s | CLIP "the inside of a room" |
| how much the picture changes in the first 5 s | singing in the first 5 s |
| | CLIP "people dancing" |

**Reported:**
- how many of these 17 point the predicted way;
- a sign test against 50%;
- each correlation with its 95% bootstrap CI, and the same after controlling for the creator's followers.

**Rule:** the hook findings "replicate" if at least 13 of 17 point the predicted way (one-sided sign test, p < 0.05).

## Exploratory (labelled as such)

- **Predictors:** TRIBE's raw inputs, AudioSet and CLIP features alone and combined, brain + content, and the real-fMRI reward readout (`analysis/bold_moments`).
- **Not possible here:** most creators have one video, so popularity can't be normalised within creator, unlike a channel-level analysis.

## Differences from SnapUGC, stated up front

- **The outcome is popularity, not 5-second retention.** Popularity is driven heavily by the creator's audience size, which the baseline includes, so the bar for brain and content features is higher.
- **Only the first 10 s is modelled,** even for long videos.

## Log

- 2026-12-02: written before any run.
- **2026-12-03, deviation: the baseline drops the creator's total likes.** This was noticed after the first, interim run (317 videos), which is below the pre-registered analysis point.
  - **The leak:** `user_likes_count` (and the identical `user_heart_count`) is the creator's *total* likes, so it includes the likes of the video being predicted. Most creators here have one or a few videos, so for a successful video this count partly *is* the outcome. In the interim run it dominated the baseline model (standardised coefficient 2.6, next largest 0.8).
  - **New primary baseline:** the list above without `log_user_likes` (`neuroengage.smpvideo.BASELINE_COLS`).
  - **Also reported:** the baseline as first registered (`ORIGINAL_PREREG_COLS`), and a stricter baseline without any creator statistics (`CREATOR_FREE_COLS`), since follower counts can also be raised by the video itself.
  - **Unchanged:** the decision rule, models, folds and the 17 directional predictions.
  - **Why:** the reason is leakage, not the interim numbers. In the interim run, brain features did not help against the original baseline; the corrected baseline had not yet been run when this change was made.
- **2026-12-26, addition (exploratory): predicted subcortical responses.** Written before run 2; the only SMP-Video results seen so far are the interim run's 317 videos, which have no subcortical predictions.
  - **What:** from run 2 on, each video also gets predictions from Meta's subcortical TRIBE v2 checkpoint, summarised for seven regions: thalamus, caudate, putamen, pallidum, hippocampus, amygdala and nucleus accumbens ([method](../analysis/subcortical/README.md)).
  - **Status:** exploratory. The primary test, its baseline and the 17 directional predictions are unchanged.
  - **One stated expectation:** following Tong et al. (2020), a higher predicted accumbens response in the first 5 s goes with higher popularity (positive Spearman correlation).
  - **Control:** the checkpoint also predicts the lateral ventricles, which hold no grey matter. If their features predict popularity as well as the seven regions' do, the subcortical result is read as a re-expression of TRIBE's inputs, not as region-specific signal.
  - **Coverage:** only videos predicted from run 2 on have subcortical predictions, so this section may cover fewer videos than the primary test.
- **2026-12-26, addition (exploratory): vertex-level comparison.** Written before run 2. The report also scores every cortical vertex (whole-video mean and first-5-s mean of each of 20,484 points) against the 98-number network summary and TRIBE's raw inputs. Exploratory; the primary test is unchanged.
