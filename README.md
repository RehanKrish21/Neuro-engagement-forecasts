# neuro-engagement-forecasting

**Can a model of the human brain tell you which short-form videos will hold attention, and the exact second viewers will leave?**

This project uses [TRIBE v2](https://github.com/facebookresearch/tribev2), Meta FAIR's open brain-encoding model, to turn any video into a *predicted* second-by-second cortical response. It then tests whether that predicted brain activity forecasts real audience behaviour (watch time, hook retention, completion, per-second drop-off) **beyond what simple baselines already capture**.

The idea comes from *neuroforecasting*: brain activity measured in a small group of people can predict how a much larger population behaves. Tong et al. (2020, *PNAS*) found that reward-related (nucleus accumbens) and aversion-related (anterior insula) responses to YouTube videos forecast their real view counts and watch time better than people's own ratings did. Running that kind of study takes an fMRI scanner. TRIBE v2 makes it possible to approximate the brain-response step *in silico*, for any video, at no scanning cost. This repo provides the pipeline to check whether that approximation is actually useful.

## Results

### Final pre-registered test (run 3): 981 videos — **supported**

Three free Kaggle runs put TRIBE v2 on **981 SnapUGC videos**. The outcome is **ECR**, the share of viewers who keep watching past 5 seconds. The [pre-registered](docs/preregistration.md) test is scored only on the **846 videos that weren't used to form the hypothesis** (everything after run 1). Every number is a held-out prediction (5-fold cross-validation) with a 95% bootstrap CI. Full report: [docs/results/run3_report.md](docs/results/run3_report.md).

![Run 3 results](docs/results/run3_snapugc_ecr.png)

| On the 846 confirmatory videos | Spearman ρ [95% CI] | Picks the better of two | Gain over metadata [95% CI] |
|---|---|---|---|
| Metadata baseline (length, title, description) | 0.18 [0.12, 0.25] | 56% | — |
| Brain features only (98 TRIBE network features) | 0.29 [0.23, 0.36] | 60% | +0.11 [0.03, 0.19] |
| Compact brain set (28 features: average + first 5 s) | 0.31 [0.25, 0.38] | 61% | +0.13 [0.05, 0.21] |
| Metadata + compact brain, one ridge model | 0.35 [0.29, 0.41] | 62% | +0.17 [0.10, 0.23] |
| **Primary: 50/50 average of metadata and brain models** | **0.29 [0.23, 0.36]** | **60%** | **+0.11 [0.07, 0.16]** |

**Verdict: supported.** The pre-registered rule says the result is supported if the gain's 95% CI lies entirely above 0, and it does. Predicted brain responses add predictive value about a video's hook beyond its metadata, on videos the hypothesis was never tuned on.

**It survives every stress test** added after an [independent code review](docs/preregistration.md#deviations-and-additions) ([full table](docs/results/run3_sensitivity.csv)):

| Check | Result |
|---|---|
| Permutation test (brain features shuffled 200×, beyond what metadata explains) | gain +0.114, **p = 0.005** (no shuffle came close: null 95th percentile −0.03) |
| 10 other cross-validation splits | gain +0.11 to +0.13, positive in **10/10** |
| Metadata baseline that models duration non-linearly | gain **+0.12 [0.08, 0.16]**: not a duration artefact |
| Videos from Snapchat's own links only / from the mirror only | **+0.13 [0.05, 0.20]** / **+0.11 [0.06, 0.16]**: not a download-source artefact |
| Can brain features tell mirror files from official ones? | barely (AUC 0.55; metadata: 0.63) |
| **Run 3's 450 videos alone** (never in any earlier look) | **+0.08 [0.02, 0.14]** |

- **Brain features are the stable part.** Across the three batches of videos, brain features score ρ = 0.25, 0.29 and 0.29. Metadata swings from 0.40 to 0.09 to 0.26, depending on which links happened to work. On run 3's fresh videos, metadata was stronger, so the gain is smaller there. It is still above zero ([by batch](docs/results/run3_by_batch.csv)).
- **Small but real.** Ordering two random videos correctly 60% of the time instead of 56% won't pick viral hits. As one signal among several, though, it holds up consistently.

### The harder question: is the "brain" step better than its own inputs? (exploratory)

TRIBE builds its brain predictions from three AI models' features. Those raw features were recorded for 846 videos (runs 2–3) and used directly as competitors, along with dedicated audio features added for run 3:

![Brain vs raw inputs](docs/results/run3_raw_comparison.png)

| On 840–846 videos | Spearman ρ [95% CI] |
|---|---|
| Metadata baseline | 0.18 [0.11, 0.25] |
| Brain features (98 numbers) | 0.33 [0.26, 0.39] |
| Raw audio features only (Wav2Vec-BERT, 4k numbers) | 0.36 [0.29, 0.42] |
| AudioSet sound model (AST embedding + tags, 1.5k numbers) | 0.39 [0.33, 0.45] |
| All raw TRIBE inputs (≈22k numbers) | 0.43 [0.37, 0.49] |
| **Raw video features (V-JEPA 2, 5.6k numbers)** | **0.47 [0.42, 0.53]** |
| **Raw video + AudioSet sound model** | **0.52 [0.46, 0.57]**, 68% of pairs right |
| Hand-crafted sound features (loudness, beats, silence, tags) | 0.22 [0.15, 0.28] |

- **No: TRIBE's predicted brain activity doesn't beat the AI features it's computed from.** It trails them by 0.10 [0.04, 0.16], and averaging brain with raw adds nothing (+0.00 [−0.03, 0.04]). The best predictor of the 5-second hook is **what the video looks like** (V-JEPA 2), plus **what it sounds like** (AST).
- **Sound matters, and a sound model catches it best.** A general-audio model (AST) predicts the hook better than TRIBE's speech model, and added to video here: 0.47 → 0.52. Hand-picked sound measures (loudness, beat, silence) carry little. *That gain did not replicate in the locked confirmation below: on fresh videos, sound added nothing to the image model.*
- **What the brain step buys is compression and interpretability.** It turns ~22,000 opaque numbers into 98 named, brain-network-level features (or 28) that keep most of the signal. That is why it's the pre-registered test: a claim about the *brain*, not about AI embeddings.
- **Which networks?** Coefficients are small and spread out, so read them as hints. The strongest are valuation (mPFC: a *lower* predicted response in the hook goes with better retention) and attention networks (more dorsal-attention variability, a stronger ventral-attention response). See [run3_report.md](docs/results/run3_report.md#largest-standardized-coefficients-ecr-baselinebrain-ridge).

### Run 4 (exploratory): content put into words — 1,340 videos

TRIBE's language input only covers *spoken* words, and its video model (V-JEPA 2) learned from video alone, with no words. Run 4 tested whether describing a video's content *in words* predicts the hook better ([full report](docs/results/run4_report.md)):

![Recognition features](docs/results/run4_recognition_comparison.png)

| On 1,205 videos | Spearman ρ [95% CI] | Picks the better of two |
|---|---|---|
| Metadata baseline | 0.21 [0.15, 0.26] | 57% |
| Title meaning (CLIP text embedding of the title) | 0.18 [0.12, 0.23] | 56% |
| On-screen text (OCR: how much, how early, what it says) | 0.21–0.23 | 57–58% |
| Spoken words (Llama 3.2 on the transcript) | 0.16 [0.10, 0.22] | 55% |
| Brain features (98) | 0.29 [0.24, 0.35] | 60% |
| **Scene labels** (CLIP: "a close-up of a face", "food"… 33 numbers) | **0.34 [0.29, 0.39]** | **62%** |
| Raw video (V-JEPA 2) | 0.46 [0.41, 0.50] | 66% |
| **CLIP image embedding** (a vision model trained with captions) | **0.51 [0.46, 0.55]** | **68%** |
| 50/50 average of V-JEPA 2 and CLIP | **0.53 [0.49, 0.57]** | **69%** |

- **Spoken words don't predict the hook, and on-screen text and titles add little.** *The locked confirmation below found titles are a partial exception: title meaning beat a weak metadata baseline on fresh videos.* Even on the 842 videos that contain speech, spoken-language features (0.23) and the predicted language network (0.20) score no better than metadata (0.22) ([speech-only table](docs/results/run4_speech_only_metrics.csv)).
- **Recognising *what is shown*, in the vocabulary of language, does.** CLIP learned to see by matching images to their captions. It beats V-JEPA 2, which learned from video alone (0.51 vs 0.46), and the two add up (0.53). Just 33 plain-language scene probabilities (0.34) beat the 98 brain features (0.29), and combining them gives 0.41.
- **Best predictor so far** (post hoc, [table](docs/results/run4_posthoc_combinations.csv)): averaging the V-JEPA 2, CLIP and AudioSet sound models gives **ρ = 0.56 [0.52, 0.60], 70% of pairs right**. Adding brain features on top doesn't help. *Confirmed number: a CLIP model frozen in advance reaches **0.54** on 595 never-used videos.*

**The pre-registered result with 1,340 videos** (descriptive; the test itself closed at run 3): gain +0.10 [0.07, 0.14], permutation p = 0.005, 10/10 fold splits. On run 4's 359 new videos alone the gain is +0.05 [−0.01, 0.11]: positive, but not conclusive by itself. Per batch of new videos the gain was +0.16, +0.09 and +0.05 ([by batch](docs/results/run4_by_batch.csv)). That spread mostly tracks how well metadata happened to do in each batch (0.10, 0.26, 0.24); brain features stayed at 0.26–0.32. The pooled estimate is the one to quote. The brain features' edge over metadata is real but modest.

### Locked confirmation on 595 never-used videos

The findings above were exploratory. Before any new data existed, I froze the trained models (with a SHA-256 checksum) and wrote down [the claims and how each would count as confirmed or refuted](docs/confirmation_claims.md). Then they were applied, unchanged, to 595 SnapUGC videos never used before ([report](docs/results/confirmation/confirmation_report.md)):

| Claim (from runs 3–4) | Verdict | On 595 fresh videos |
|---|---|---|
| CLIP image model beats metadata | ✅ **confirmed** | CLIP **0.54** vs metadata 0.13; gain +0.41 [0.32, 0.50] |
| 33 scene labels beat metadata | ✅ **confirmed** | 0.39; gain +0.26 [0.16, 0.36] |
| The hook directions (meme, text on screen, loud start, early silence…) hold | ✅ **confirmed** | **15 of 17** as predicted (sign test p = 0.001) |
| Sound adds to vision | ⚪ inconclusive | averaging in sound: −0.01 [−0.05, +0.02] |
| Words add nothing beyond metadata | ❌ **refuted** | title meaning +0.10 [0.02, 0.18]; on-screen text +0.08 [−0.03, 0.17] |

- **The core findings hold on genuinely new data:** what the opening *shows* (CLIP, scene labels) predicts the hook, and the "what hooks people" pattern replicates.
- **Two claims didn't survive:** sound did not add to vision on fresh videos, and titles do carry some signal.
- **The real-fMRI reward readout goes against the hook: ✅ confirmed** (claim B4). On the 595 fresh videos, ρ = **−0.288** [−0.360, −0.209]; the exploratory value was −0.27 ([report](docs/results/confirmation/tier_b4_report.md)). The readout itself is weak (held-out r = 0.19 against measured accumbens responses).
- **The three TRIBE claims** (B1–B3) are in progress: 392 of the 595 videos have predictions after the first GPU session. By the [procedure fixed in advance](docs/confirmation_claims.md#tier-b-procedure-written-2026-12-28-before-any-tier-b-data-exists), nothing is scored until every video has been tried.

### Does TRIBE reproduce real brain responses to short clips? Only an in-sample check so far

I ran TRIBE on 102 three-second clips for which 10 people's real brain responses are public (BOLD Moments).
- **Fit:** where the cortex responds reliably, TRIBE's predictions reach about **60% of the best achievable accuracy**, given the noise in the real data.
- **Clip identification:** it **picks the right clip out of 101** from its predicted brain pattern **17–22% of the time** (chance: 1%).

**Correction (2026-12-22): this is not an independent test.** TRIBE v2 was trained on BOLD Moments itself (`Lahner2024Bold` in its released config), and its train/validation split is by scanner run, not by clip. About 90% of the runs went into training, and each test clip appears in most test runs, so TRIBE had almost certainly seen these clips together with these 10 people's responses to them. So these numbers show how well TRIBE fits clips it was trained on. They **don't** show that it generalises to new short clips, and they don't rule out that TRIBE is weaker on short social videos. An earlier version of this section said they did; that was wrong. A fair test needs short-clip fMRI outside TRIBE's training data, such as Spacetop ([details](analysis/bold_moments/README.md#step-5-tribe-vs-real-responses-to-short-clips-an-in-sample-check-2026-12-05)).

### Anatomy of the hook: what goes with viewers staying? (exploratory, 1,340 videos)

![What hooks people](analysis/hook_anatomy/what_hooks_people.png)

- **Openings that hold viewers:** meme-style images (+22 percentage points of viewers staying, top vs bottom quarter), **text on screen** (+11 to +16), sports (+14), a **loud first second** (+11), early speech, laughter, visual change.
- **Openings that lose viewers:** **silence in the first 2 s** (−12), a slow start to speech (−10), face close-ups (−9), dark or scenic shots, singing, dancing.
- **Holding the rest constant,** text on screen, meme-style images, sports and visual change still help, and singing, dancing and early silence still hurt.
- **Second by second** ([figure](analysis/hook_anatomy/per_second.png)): a lower predicted valuation (medial prefrontal) response from the *second* second on goes with a better hook (−0.17 to −0.20). But second-by-second brain detail predicts no better than the opening's average.

Associations, not causes; details in [analysis/hook_anatomy](analysis/hook_anatomy/).

### Real brain data: reward responses to short clips

TRIBE only predicts the cortex, but the classic neuroforecasting signal for video engagement comes from the **nucleus accumbens**, a deep reward region. Using public fMRI from the [BOLD Moments Dataset](https://doi.org/10.18112/openneuro.ds005165.v1.0.4) (10 people, 1,102 three-second clips, CC0), I measured *real* responses in reward, salience and valuation regions, learned to predict them from a clip's images, and applied those predictions to the Snapchat videos ([full analysis](analysis/bold_moments/)).

| | Nucleus accumbens (reward) | Salience (reward + insula) |
|---|---|---|
| Reliability of the 10-person response | 0.33 | — |
| Predicted from a clip's images (102 held-out clips) | r = 0.19 (p = 0.03) | r = 0.27 (p = 0.002) |
| **Predicted response vs Snapchat hook (1,340 videos)** | **ρ = −0.27**, p = 0.008 vs shuffled-brain readouts | **ρ = −0.26**, p = 0.006 |
| Added to the metadata baseline | 0.22 → **0.34** | |

- **Real brain data adds a signal TRIBE can't provide.** The reward region responds reliably to what a clip shows. In the scanner it peaked for consumption: drinking, chewing, baking.
- **Transferred to Snapchat, it predicts the hook, in the opposite direction to the classic finding.** Openings with a high predicted reward response (face close-ups, food) hold viewers *less*. Low ones (memes, sports, games) hold them more.
- **It's mostly a content signal.** Beyond CLIP's scene labels it adds only +0.02, and Snapchat openings look very different from the scanner's everyday clips (a classifier separates them with AUC 0.996). A clean test of "reward response → engagement" would need fMRI recorded on short-form videos.

### Earlier runs

<details>
<summary>Run 2 (interim, 531 videos) and run 1 (exploratory, 135 videos)</summary>

#### Run 2 (interim): 531 videos

Run 2 added 396 new SnapUGC videos (531 in total; dead Snapchat links were filled from a Hugging Face copy of the same videos). The [pre-registered](docs/preregistration.md) test uses only the **396 videos that weren't in run 1**, since run 1 is where the hypothesis came from. Outcome: **ECR**, the share of viewers who stay past 5 s. Held-out predictions, 95% bootstrap CIs. Full report: [docs/results/run2_report.md](docs/results/run2_report.md).

![Run 2 results](docs/results/run2_snapugc_ecr.png)

| On the 396 new videos | Spearman ρ [95% CI] | Picks the better of two | Gain over metadata [95% CI] |
|---|---|---|---|
| Metadata baseline (length, title, description) | 0.09 [−0.01, 0.19] | 53% | — |
| **Brain features only** (98 TRIBE network features) | **0.25 [0.16, 0.34]** | **58.5%** | +0.16 [0.05, 0.28] |
| Compact brain set (28 features: average + first 5 s) | 0.30 [0.21, 0.39] | 60% | +0.21 [0.09, 0.33] |
| **Primary: 50/50 average of metadata and brain models** | **0.22 [0.12, 0.31]** | 57.5% | **+0.13 [0.06, 0.19]** |

- **Interim result: predicted brain responses add real predictive value beyond metadata.** On videos the hypothesis was never tuned on, the primary comparison's gain interval sits entirely above zero. The pre-registered *final* test is scheduled at ≥ 700 videos, so this is reported as interim, not final.
- **Brain features generalised and metadata didn't.** On run 1's videos, metadata still scores 0.36. On the new ones it scores 0.09. Run 1 could only use videos whose Snapchat links still worked, and that subset flattered metadata. Brain features score 0.22–0.25 in both groups.


#### Run 2: brain vs raw inputs

TRIBE builds its brain predictions from three AI models' features. Those raw features were recorded during run 2 (396 videos) and used directly as a competing predictor:

![Brain vs raw inputs](docs/results/run2_raw_comparison.png)

| On 396 videos | Spearman ρ [95% CI] | vs all raw features [95% CI] |
|---|---|---|
| All raw features (≈22k numbers per video) | 0.36 [0.27, 0.44] | — |
| Raw **video** features only (V-JEPA 2) | **0.43 [0.35, 0.51]** | +0.07 [−0.01, 0.15] |
| Raw audio features only (Wav2Vec-BERT) | 0.28 [0.19, 0.38] | −0.07 [−0.15, 0.01] |
| Raw text features only (Llama 3.2) | 0.16 [0.07, 0.26] | −0.19 [−0.28, −0.10] |
| Brain features (98 numbers) | 0.30 [0.21, 0.39] | −0.06 [−0.15, 0.04] |
| 50/50 average of raw and brain | 0.38 [0.30, 0.47] | +0.03 [−0.02, 0.08] |

- **No: TRIBE's predicted brain activity does not beat the AI features it's computed from.** The best single predictor of the 5-second hook is V-JEPA 2's *video* representation (ρ = 0.43). Most of the signal is visual.
- **What the brain step does buy is compression and interpretability.** It turns ~22,000 opaque numbers into 98 (or 28) named, brain-network-level features that keep most of the predictive signal. Its predictions only partly overlap with the raw model's (ρ = 0.41 between them).
- This was added before run 2 as an exploratory analysis (logged in the preregistration), not part of the primary test.

#### Run 1 (exploratory): 135 real Snapchat videos

TRIBE v2 was run on 135 videos from [SnapUGC](https://github.com/dasongli1/SnapUGC_Engagement) on free Kaggle T4 GPUs. The outcome is **ECR**, the share of viewers who keep watching past 5 seconds (a "hook" score). Every number below is computed on videos the model did not see during training (5-fold cross-validation); intervals are 95% bootstrap CIs over videos.

![Run 1 results](docs/results/run1_snapugc_ecr.png)

| Model | Spearman ρ with ECR [95% CI] | Picks the better of two videos [95% CI] |
|---|---|---|
| Baseline: length + title/description stats | 0.35 [0.19, 0.48] | 61% [56, 66] |
| **Brain features only** (TRIBE-predicted networks) | **0.29 [0.13, 0.43]** | **60% [54, 65]** |
| Baseline + brain, one ridge model | 0.33 [0.17, 0.46] | 61% [56, 66] |
| 50/50 average of baseline and brain *(chosen after seeing these results)* | 0.38 [0.23, 0.51] | 63% [58, 67] |

What this does and doesn't show:
- **Predicted brain activity alone carries real signal about the hook.** Its interval stays clearly above zero, and it orders pairs of unseen videos correctly about 60% of the time (chance is 50%).
- **It is on par with simple metadata, not better.** The brain-minus-baseline difference is −0.06 [−0.24, +0.13]. With 135 videos this sample can't separate them.
- **It may be complementary.** Brain and baseline predictions correlate only 0.36, and brain predictions still track ECR after accounting for the baseline (partial ρ = 0.19). A single combined model with 101 features couldn't exploit this on ~108 training videos per fold. A simple 50/50 average scored higher (gain +0.03 [−0.07, +0.14]), but it was picked after seeing the data, so it's a hypothesis, not a finding.

</details>

### Next
- **Second dataset, in progress: [SMP-Video](https://huggingface.co/datasets/smpchallenge/SMP-Video)** (4,000 TikTok videos with creator statistics). Does a video's opening predict its *popularity* beyond the creator's follower count, on creators the model never saw? And do the SnapUGC hook findings replicate? [Pre-registered](docs/preregistration_smpvideo.md) before any run; notebook: `notebooks/kaggle_smpvideo.ipynb`.
- **Vertex-level check, ready to run:** the brain features here are a 98-number summary of 20,484 predicted cortical points. [`notebooks/kaggle_snapugc_vertex.ipynb`](notebooks/kaggle_snapugc_vertex.ipynb) (CPU, no new videos) scores every point on the same videos, to tell whether the summary or TRIBE's output is what falls short of TRIBE's raw inputs. No result yet.
- **Brain recordings on short-form video itself** (EEG or fMRI through a university lab): the clean test of "reward response → engagement".
- **A demo:** upload a clip, get a hook score and a second-by-second explanation.

Every run's held-out predictions are in [docs/results/](docs/results/) for anyone to re-check.

<details>
<summary>Pipeline check on synthetic data</summary>

![Pipeline demo on synthetic data](docs/demo_summary.png)

> **Synthetic data** with a planted signal (`neuroengage demo`). It shows the evaluation pipeline works end to end and recovers a known effect; it is **not** a result about real videos. A matching null run (`neuroengage demo --null`) confirms that the brain features add nothing when no signal is planted.
</details>

---

## How it works

```mermaid
flowchart LR
    V[Video .mp4] --> T["TRIBE v2<br/>V-JEPA 2 · Wav2Vec-BERT · Llama 3.2<br/>→ transformer"]
    T --> P["Predicted cortical response<br/>fsaverage5, 20,484 vertices × 1 s"]
    P --> N["10 functional networks<br/>(HCP-MMP1 areas)<br/>+ global + pattern shift"]
    N --> F1["Video features<br/>hook, mean, slope, peaks…"]
    N --> F2["Per-second features<br/>value, z, delta, lags"]
    R[Audience retention curves] --> Y1["Video targets<br/>avg / hook / completion<br/>(z-scored within creator)"]
    R --> Y2["Per-second drop-off hazard"]
    F1 & Y1 --> M1["Grouped CV:<br/>baseline vs brain vs both"]
    F2 & Y2 --> M2["Grouped CV:<br/>position vs position+brain"]
```

1. **Extract** (`neuroengage extract`): run TRIBE v2 on each video. TRIBE outputs one prediction per second, already shifted 5 s to undo hemodynamic lag, so row *t* lines up with second *t* of the video.
2. **Summarize** into networks (`neuroengage.rois`). Single vertices are noisy and hard to interpret, so they are averaged into networks the literature ties to attention and valuation:

   | Network | HCP-MMP1 areas (examples) | Why it's here |
   |---|---|---|
   | `valuation_mpfc` | 10r, 10v, OFC, 25, s32 | Valuation. Cortical stand-in for ventral-striatum "reward" signals |
   | `salience_insula` | AAIC, AVI, MI, FOP4/5 | Anterior insula forecasts aversion and skipping (Tong et al., 2020) |
   | `dorsal_attention` | FEF, LIP, IPS1, 7PC | Sustained, goal-directed attention |
   | `ventral_attention` | PGi, PFm, PF, STV | Reorienting to surprising or salient events |
   | `default_mode` | 7m, 31pv, v23ab, RSC | Rises when attention drifts (mind-wandering) |
   | `visual_early`, `visual_motion`, `face_body`, `auditory`, `language` | V1–V4, MT, FFC, A1, STS, 44/45 … | Sensory and narrative drive |

   Two composite signals: **`affect_balance`** = valuation − insula ("rewarding and not aversive"), and **`attention_index`** = dorsal attention − default mode (focused versus drifting). **`pattern_shift`** is 1 − the correlation between consecutive whole-cortex patterns, which spikes at event boundaries such as cuts, reveals and topic changes.
3. **Featurize** (`neuroengage.features`) at two levels:
   - *video level*: per signal, the mean, variability, first-3-second "hook" value, hook versus rest, trend, late versus early, and peak timing;
   - *second level*: per signal, the raw value, within-video z-score, change from the previous second, rolling mean, and lags.
4. **Evaluate** (`neuroengage.modeling`). Every comparison runs on identical folds:
   - **Video level** (ridge regression): `baseline` (duration and metadata) vs `brain` vs `baseline+brain`. Folds hold out **whole creators**. Targets are z-scored **within creator**, because raw views mostly measure audience size. The question becomes "is this video better than this creator's usual?", which is what a content decision can actually change.
   - **Drop-off** (gradient boosting): `position` (seconds into the video) vs `position+brain`. Folds hold out **whole videos**. The metric is within-video rank correlation between predicted and actual drop-off, excluding the first 3 s, since every video loses most viewers at the start.
5. **Score** new drafts (`neuroengage score`): get a predicted relative-retention score per video and a per-second drop-off risk curve, so you can see *where* a draft is likely to lose people.

## Quickstart (no GPU needed)

```bash
git clone https://github.com/RehanKrish21/Neuro-engagement-forecasts.git
cd Neuro-engagement-forecasts
pip install -e ".[test]"
pytest -q                                 # 76 tests
neuroengage demo --out results/demo       # synthetic data with planted signal
neuroengage demo --null --out results/null  # control: no signal → no gain
neuroengage demo --snapugc --out results/snap  # per-video scores, SnapUGC-shaped
```

Each run writes `report.md`, `summary.png`, metrics CSVs, out-of-fold predictions and fitted models to the output folder.

## Running on real videos

**1. Install TRIBE v2.** It needs a GPU, Python ≥ 3.11, and approved access to [`meta-llama/Llama-3.2-3B`](https://huggingface.co/meta-llama/Llama-3.2-3B) on Hugging Face.

```bash
git clone https://github.com/facebookresearch/tribev2 && pip install -e "tribev2[plotting]"
pip install -U huggingface_hub   # the old `huggingface-cli` was replaced by `hf`
hf auth login                    # paste a read token from huggingface.co/settings/tokens
```

**2. Prepare two CSVs** (see `examples/`):

- `videos.csv`: `video_id, creator_id, path, duration_s` plus any baseline columns (`log_followers`, `post_hour`, …)
- `retention.csv`: `video_id, t, retention`, the fraction of starting viewers still watching at second `t`. For YouTube, the Analytics API audience-retention report (`elapsedVideoTimeRatio`, `audienceWatchRatio`) converts with `neuroengage.retention.from_youtube`. Curves are interpolated onto 1-second steps and forced to never increase.

**3. Run:**

```bash
neuroengage extract --manifest videos.csv --out work
neuroengage train --manifest videos.csv --timeseries work/network_timeseries \
    --retention retention.csv --baseline-cols duration_s,log_followers,post_hour --out results/run
neuroengage score --models results/run/models.joblib --timeseries work_new/network_timeseries \
    --manifest new_videos.csv --out results/scores
```

**Optional: deep brain regions.** Add `--subcortical` to `extract` to also predict the nucleus accumbens, caudate, putamen, amygdala, hippocampus, thalamus and pallidum with Meta's [subcortical checkpoint](https://huggingface.co/facebook/tribev2-subcortical) (CC BY-NC 4.0). It reuses the features TRIBE already computes, so it adds under a second per video. `neuroengage subcortical-from-preds --out work` then writes `work/subcortical_timeseries`, and `train-scores --subcortical-from work/subcortical_timeseries` adds the comparison to the report ([method and limits](analysis/subcortical/README.md)).

A few hundred videos across several creators is the minimum for the video-level comparison to say anything. The per-second model gets far more rows per video, so it becomes informative sooner.

## Public benchmark: SnapUGC

[SnapUGC](https://github.com/dasongli1/SnapUGC_Engagement) (Li et al., ECCV 2024) is the largest public short-video engagement dataset: Snapchat Spotlight videos (5–60 s, each with more than 2,000 views). Its download is a **label file**, not a video archive: `train_data.csv` has 106,192 rows with `Id, Title, Description, Download_link, ECR`. The videos are fetched from each row's `Download_link`, so you only download the ones you need. Labels:

- **ECR** (engagement continuation rate): the share of viewers who stay at least **5 seconds**. In other words, a hook score. This is the target in the train file.
- **NAWP** (normalized average watch percentage): how much of the video people watch. Described in the paper but absent from `train_data.csv`; it is used automatically when a label file has it.

There are no per-second retention curves or creator IDs, so use `train-scores`, which evaluates per-video targets with shuffled K-fold. The default hook window is 5 s to match ECR.

```bash
# 1. Get train_data.csv via dataset/readme.md in the SnapUGC repo, then download a stratified sample
#    (30% extra for dead links; resumable; failures logged in _download_log.csv):
neuroengage snapugc-download --labels train_data.csv --videos-dir snapugc/videos --n 3000
neuroengage snapugc-prepare --labels train_data.csv --videos-dir snapugc/videos \
    --n 3000 --out work/snapugc_manifest.csv
# 2. Run TRIBE v2 (GPU). Resumable: re-running skips finished videos; failures go to failures.csv
neuroengage extract --manifest work/snapugc_manifest.csv --out work/snapugc
# 3. Compare baseline vs brain vs both
neuroengage train-scores --manifest work/snapugc_manifest.csv \
    --timeseries work/snapugc/network_timeseries --targets nawp,ecr \
    --baseline-cols duration_s,title_n_words,has_description --out results/snapugc
```

Label column names are detected automatically (`Id`, `NAWP`, `ECR`, any case). If your copy names them differently, override with `--id-col / --nawp-col / --ecr-col`. Check SnapUGC's terms of use before using the data.

![SnapUGC-style demo on synthetic data](docs/snapugc_demo_summary.png)

> Synthetic again (`neuroengage demo --snapugc`). This shows the per-video pipeline end to end, not a result on SnapUGC itself.

## Running on a GPU: Colab or Modal

TRIBE v2 runs V-JEPA 2 (video), Wav2Vec-BERT (audio) and Llama 3.2-3B (text) for every video, so it needs a GPU. **A100, L40S or L4 are recommended**: a 16 GB T4 will likely run out of memory. Everything after extraction runs on CPU.

**Google Colab**: [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RehanKrish21/Neuro-engagement-forecasts/blob/main/notebooks/colab_snapugc.ipynb)

The notebook installs everything, runs a one-video smoke test, downloads SnapUGC, and runs a stratified subset. By default everything stays on the Colab machine (no Google Drive access needed) and you download a results zip at the end. Set `USE_DRIVE = True` if you want runs to survive disconnects.

**Kaggle** (free, ~29 GB RAM, ~30 GPU h/week, can run in the background for up to 12 h): [![Open in Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/RehanKrish21/Neuro-engagement-forecasts/blob/main/notebooks/kaggle_snapugc.ipynb)

Or in Kaggle: *Create → New Notebook → File → Import Notebook → GitHub* and paste `notebooks/kaggle_snapugc.ipynb`'s URL. In the notebook settings, turn on GPU (T4 x2) and Internet and add `HF_TOKEN` as a secret. For the full run, use *Save Version → Save & Run All*: it runs with the browser closed, uses both GPUs, and stops itself before the 12 h limit. Every TRIBE/torch step runs as a separate `neuroengage` command, so the notebook never needs a restart.

**Modal** (`cloud/modal_app.py`): best for larger runs, because it splits the videos across several GPUs at once and you only pay while they run.

```bash
pip install modal && modal setup
modal secret create huggingface HF_TOKEN=hf_xxx        # token with Llama 3.2 access
modal volume create neuroengage-data
modal run cloud/modal_app.py::download --split train --n 3000  # labels + sampled videos → volume
modal run cloud/modal_app.py --labels <csv> --videos-dir <dir> --n 50 --shards 1    # pilot
modal run cloud/modal_app.py --labels <csv> --videos-dir <dir> --n 3000 --shards 8  # 8 GPUs in parallel
modal volume get neuroengage-data /runs/snapugc_n3000_seed0/results ./results
```

**Speed.** On a T4 almost all the time goes to the V-JEPA 2 video model (~30 GPU-seconds per second of video in float32, i.e. ~5–6 min for a typical 10 s clip). Two things help:
- `neuroengage.parallel.run_extract_on_gpus` (used by the Kaggle notebook) runs one worker per GPU, so Kaggle's *T4 x2* processes two videos at once.
- `--precision fp16` (or `TribeExtractor(precision="fp16")`) runs feature extraction under float16 autocast, much faster on T4s. Large models can drift or overflow in float16, so the Kaggle notebook first compares fp16 with fp32 on two videos and only switches if every network agrees at r ≥ 0.98. Videos with non-finite predictions fail instead of being saved.

Elsewhere (any GPU box), the same split works by hand: `neuroengage extract --shard-index K --num-shards N` on each machine, then `neuroengage merge-shards`.

## More data: what's available (checked 2026-11-24)

**Short videos with engagement labels**
- **SnapUGC copy on Hugging Face** (`tcm03/SnapUGC_0..3`, unofficial): 121,506 SnapUGC videos named by their official IDs, full length. `snapugc-download --mirror tcm03` uses it for dead official links; labels still come from SnapUGC's own CSV.
- **SMP-Video** ([`smpchallenge/SMP-Video`](https://huggingface.co/datasets/smpchallenge/SMP-Video), gated, benchmark license): ~6,000 video files *grouped by user*, with popularity labels. A second dataset, and one where creator-grouped evaluation is possible.
- **MicroLens** (Westlake, research-only): up to ~1M videos with like and view counts; longer than Spotlight clips.
- No public dataset has true **per-second retention curves**; for the drop-off model, a channel's own YouTube Analytics remains the source.

**Real brain data**
- **Tong et al. 2020** ([OSF 6c4xd](https://osf.io/6c4xd/)): per-video *measured* nucleus accumbens, anterior insula, mPFC and PCC activity plus YouTube outcomes for 32 videos (National Geographic / Animal Planet / Discovery clips under 3 min). The video links aren't published, so an in-silico replication needs the list from the authors.
- **Spacetop** ([OpenNeuro ds005256](https://openneuro.org/datasets/ds005256), CC0, ~101 participants, 2.2 TB): includes a **short-video** task (~5 s social clips) and 2 h of movie clips. Not in TRIBE v2's training data, so it can test how well TRIBE predicts real brain responses to short clips.
- **Emo-FilM** ([OpenNeuro ds004892](https://openneuro.org/datasets/ds004892), CC0, 30 participants): 14 short films with moment-by-moment emotion ratings and physiology. A good fit for amygdala and insula questions.
- Caution: TRIBE v2 was trained on Algonauts/CNeuroMod, **BOLD Moments**, Lebel and Wen data, so those can't test it fairly.

## What would count as a real result

- `baseline+brain` beats `baseline` on held-out creators, in most folds, by a margin larger than the fold-to-fold spread.
- `position+brain` beats `position` for per-second drop-off.
- The gain holds against a **stronger baseline**: the raw V-JEPA 2 / Wav2Vec-BERT / Llama embeddings TRIBE is built on. Add them as baseline columns. If the brain-network layer doesn't beat its own inputs, the "brain" framing isn't adding predictive value (it may still add interpretability).
- The same analysis run with `--null`-style shuffled targets shows no gain.

## Limitations 

- The TRIBE v2 weights used here cover **cortex only**, while the ventral striatum and midbrain, where reward-prediction signals live, are subcortical. The `valuation_mpfc` network is a cortical proxy for valuation, not a dopamine readout. Meta has since published a subcortical checkpoint ([facebook/tribev2-subcortical](https://huggingface.co/facebook/tribev2-subcortical), CC BY-NC 4.0). `neuroengage extract --subcortical` now runs it alongside the cortical model ([method](analysis/subcortical/README.md)); there are no results from it yet, and its accuracy on real subcortical responses hasn't been tested here.
- **Average brain, average viewer.** TRIBE predicts the response of an average participant from its training cohorts. Your audience may differ.
- **Predicted, not measured.** Errors in TRIBE's predictions carry straight into the features. Treat everything here as a hypothesis generator until it is validated on real outcomes.
- **Correlational.** A feature that predicts retention is not necessarily a lever you can pull.
- **License.** This repository's code is MIT. TRIBE v2 is **CC BY-NC 4.0 (non-commercial)** and is not bundled here. Llama 3.2 has its own license. Commercial use of TRIBE-derived outputs needs permission from Meta.

## Roadmap

- [x] SnapUGC support (label file + sampled video download; ECR / NAWP targets)
- [x] Run TRIBE v2 on a SnapUGC subset and publish the real comparison (run 1, 135 videos)
- [x] Run 2: 531 videos, interim pre-registered test + raw-feature comparison
- [x] Run 3: 981 videos, final pre-registered test (supported) + sensitivity checks + audio features
- [x] Run 4: 1,340 videos, recognition features (CLIP, OCR, titles) + speech-only language check
- [ ] Run on a real channel's back catalogue with YouTube Analytics retention curves
- [x] Raw-feature baseline: TRIBE's own V-JEPA 2 / Wav2Vec-BERT / Llama 3.2 inputs, recorded during extraction (v0.8.0)
- [x] Real fMRI reward/salience responses to short clips (BOLD Moments): reliability + content readout
- [x] Apply the real-brain readouts to SnapUGC and test against ECR
- [ ] Multi-task fine-tune: engagement head on TRIBE's latent space, keeping the brain-prediction loss as a regularizer
- [x] Anatomy of the hook: interpretable features + second-by-second analysis
- [x] Subcortical predictions (Meta's `tribev2-subcortical` checkpoint) alongside the cortical ones (v0.17.0)
- [ ] First results with subcortical predictions (next SMP-Video run), with the ventricle control
- [x] Locked confirmation, claim B4: real-fMRI reward readout vs the hook on 595 fresh videos (confirmed, ρ = −0.29)
- [ ] Locked confirmation, claims B1–B3: TRIBE on the 595 fresh videos (392 done after session 1; scored once all are tried)
- [ ] Vertex-level check: all 20,484 predicted points vs the 98-number summary (code and CPU notebook ready, v0.18.0)
- [ ] Per-second "drop-off risk" visualizer synced to video playback

## Project layout

```
src/neuroengage/
  tribe_runner.py   TRIBE v2 wrapper: video → per-second cortical (and optionally subcortical) predictions (cached .npz)
  rois.py           HCP-MMP1 network definitions, network time series, pattern shift; subcortical regions
  features.py       video-level and per-second features, composite signals
  vertex.py         per-vertex summaries of the cortical predictions (vertex-level check)
  retention.py      retention curves → per-second hazard and video targets
  modeling.py       grouped CV, creator normalization, feature-set comparison
  pipeline.py       end-to-end train/evaluate → report.md + figure + models
  sensitivity.py    permutation test, repeated CV, flexible-duration baseline, video-source checks
  snapugc.py        SnapUGC label loader + stratified subsampling → manifest
  confirm.py        locked confirmation: frozen models (SHA-256 checked) applied to never-used videos
  packing.py        pack run outputs into a few archives (Kaggle attachments) and unpack them
  smpvideo.py       SMP-Video (TikTok) loader, creator-aware baseline, fetch + cut openings from the Hub
  audio.py          sound features: loudness/silence/onsets/beat + AudioSet tags & embedding (AST)
  recognition.py    content in words: CLIP scene labels/embeddings, on-screen text (OCR), title meaning
  parallel.py       one extraction worker per GPU, progress/ETA, merge
  synthetic.py      planted-signal and null synthetic data for demos/tests
  cli.py            neuroengage {demo, extract, audio-extract, recognition-extract, merge-shards, timeseries-from-preds, train, train-scores, snapugc-download, snapugc-prepare, score}
notebooks/colab_snapugc.ipynb   Colab: install → smoke test → SnapUGC run on a GPU
notebooks/kaggle_snapugc.ipynb  Kaggle: same, plus background 'Save & Run All' runs
notebooks/kaggle_smpvideo.ipynb Kaggle: second dataset (TikTok popularity, creator-held-out)
notebooks/kaggle_snapugc_confirm.ipynb  Kaggle: locked confirmation on never-used SnapUGC videos (Stage A: content, CPU; Stage B: brain claims, GPU)
notebooks/kaggle_bmd_tribe.ipynb       Kaggle (GPU): TRIBE on BOLD Moments test clips (validation vs real fMRI)
notebooks/kaggle_snapugc_vertex.ipynb  Kaggle (CPU): every cortical vertex vs the 98-number network summary
cloud/modal_app.py              Modal: same pipeline, sharded across several GPUs
analysis/bold_moments/         real fMRI (BOLD Moments): reward/salience readouts -> SnapUGC
analysis/hook_anatomy/         what goes with a better hook; second-by-second analysis
analysis/subcortical/          how subcortical predictions are produced and labelled by region
tests/              76 tests, including signal-recovery and null-control checks
```

## References

- d'Ascoli, S. et al. (2026). *A foundation model of vision, audition, and language for in-silico neuroscience* (TRIBE v2). arXiv:2605.04326. Code: [facebookresearch/tribev2](https://github.com/facebookresearch/tribev2)
- d'Ascoli, S. et al. (2025). *TRIBE: TRImodal Brain Encoder for whole-brain fMRI response prediction*. [arXiv:2507.22229](https://arxiv.org/abs/2507.22229). 1st place, Algonauts 2025.
- Tong, L. C., Acikalin, M. Y., Genevsky, A., Shiv, B., & Knutson, B. (2020). Brain activity forecasts video engagement in an internet attention market. *PNAS*, 117(12), 6936–6941.
- Knutson, B., & Genevsky, A. (2018). Neuroforecasting aggregate choice. *Current Directions in Psychological Science*, 27(2), 110–115.
- Dmochowski, J. P. et al. (2014). Audience preferences are predicted by temporal reliability of neural processing. *Nature Communications*, 5, 4567.
- Falk, E. B., Berkman, E. T., & Lieberman, M. D. (2012). From neural responses to population behavior: neural focus group predicts population-level media effects. *Psychological Science*, 23(5), 439–445.
- Glasser, M. F. et al. (2016). A multi-modal parcellation of human cerebral cortex. *Nature*, 536, 171–178.
