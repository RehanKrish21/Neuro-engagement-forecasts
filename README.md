# neuro-engagement-forecasting

**Can a model of the human brain tell you which short-form videos will hold attention, and the exact second viewers will leave?**

This project uses [TRIBE v2](https://github.com/facebookresearch/tribev2), Meta FAIR's open brain-encoding model, to turn any video into a *predicted* second-by-second cortical response. It then tests whether that predicted brain activity forecasts real audience behaviour (watch time, hook retention, completion, per-second drop-off) **beyond what simple baselines already capture**.

The idea comes from *neuroforecasting*: brain activity measured in a small group of people can predict how a much larger population behaves. Tong et al. (2020, *PNAS*) found that reward-related (nucleus accumbens) and aversion-related (anterior insula) responses to YouTube videos forecast their real view counts and watch time better than people's own ratings did. Running that kind of study takes an fMRI scanner. TRIBE v2 makes it possible to approximate the brain-response step *in silico*, for any video, at no scanning cost. This repo provides the pipeline to check whether that approximation is actually useful.

## Results so far

### Run 2 (interim, pre-registered): 531 videos

Run 2 added 396 new SnapUGC videos (531 in total; dead Snapchat links were filled from a Hugging Face copy of the same videos). The [pre-registered](docs/preregistration.md) test uses only the **396 videos that weren't in run 1**, since run 1 is where the hypothesis came from. Outcome: **ECR**, the share of viewers who stay past 5 s. Held-out predictions, 95% bootstrap CIs. Full report: [docs/results/run2_report.md](docs/results/run2_report.md).

![Run 2 results](docs/results/run2_snapugc_ecr.png)

| On the 396 new videos | Spearman ρ [95% CI] | Picks the better of two | Gain over metadata [95% CI] |
|---|---|---|---|
| Metadata baseline (length, title, description) | 0.09 [−0.01, 0.19] | 53% | — |
| **Brain features only** (98 TRIBE network features) | **0.25 [0.16, 0.34]** | **58.5%** | +0.16 [0.05, 0.28] |
| Compact brain set (28 features: average + first 5 s) | 0.30 [0.21, 0.39] | 60% | +0.21 [0.09, 0.33] |
| **Primary: 50/50 average of metadata and brain models** | **0.22 [0.12, 0.31]** | 57.5% | **+0.13 [0.06, 0.19]** |

- **Interim result: predicted brain responses add real predictive value beyond metadata.** On videos the hypothesis was never tuned on, the primary comparison's gain interval sits entirely above zero. The pre-registered *final* test is scheduled at ≥ 700 videos, so this is reported as interim, not final.
- **Independent code review (2026-11-30).** Before run 3, the pipeline was reviewed by a separate agent with no access to this analysis's conclusions. It found no data leakage or ID-matching errors in the pre-registered path. It also flagged that the bootstrap interval ignores model-refitting variance. From run 3, the primary result is also reported with a permutation p-value, 10 other fold splits, a baseline that models duration non-linearly, and checks that a video's download source (Snapchat link vs mirror) doesn't explain the result. Details are in the [preregistration](docs/preregistration.md#deviations-and-additions).
- **Brain features generalised and metadata didn't.** On run 1's videos, metadata still scores 0.36. On the new ones it scores 0.09. Run 1 could only use videos whose Snapchat links still worked, and that subset flattered metadata. Brain features score 0.22–0.25 in both groups.

### The harder question: does the "brain" step beat its own inputs? (exploratory)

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

### Run 1 (exploratory): 135 real Snapchat videos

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

### Next
One more run takes the sample past the pre-registered 700 videos for the final test. It also adds **audio features built for music and sound** (TRIBE hears videos through a speech model): loudness and silence in the opening, beats and tempo, and AudioSet-trained tags for speech, music, singing and laughter, second by second. These go into an exploratory comparison against brain and video features. Then: which brain networks carry the signal, and whether the raw video features plus brain features hold up on a second dataset (SMP-Video). Every run's held-out predictions are in [docs/results/](docs/results/) for anyone to re-check.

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
pytest -q                                 # 62 tests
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

- TRIBE v2's released weights cover **cortex only**, while the ventral striatum and midbrain, where reward-prediction signals live, are subcortical. The `valuation_mpfc` network is a cortical proxy for valuation, not a dopamine readout. The TRIBE repo includes a subcortical training grid (`tribev2.grids.run_subcortical`), which is the natural next step.
- **Average brain, average viewer.** TRIBE predicts the response of an average participant from its training cohorts. Your audience may differ.
- **Predicted, not measured.** Errors in TRIBE's predictions carry straight into the features. Treat everything here as a hypothesis generator until it is validated on real outcomes.
- **Correlational.** A feature that predicts retention is not necessarily a lever you can pull.
- **License.** This repository's code is MIT. TRIBE v2 is **CC BY-NC 4.0 (non-commercial)** and is not bundled here. Llama 3.2 has its own license. Commercial use of TRIBE-derived outputs needs permission from Meta.

## Roadmap

- [x] SnapUGC support (label file + sampled video download; ECR / NAWP targets)
- [x] Run TRIBE v2 on a SnapUGC subset and publish the real comparison (run 1, 135 videos)
- [x] Run 2: 531 videos, interim pre-registered test + raw-feature comparison
- [ ] Run 3: pass 700 videos for the final pre-registered test (+ exploratory audio features)
- [ ] Run on a real channel's back catalogue with YouTube Analytics retention curves
- [x] Raw-feature baseline: TRIBE's own V-JEPA 2 / Wav2Vec-BERT / Llama 3.2 inputs, recorded during extraction (v0.8.0)
- [ ] Train a subcortical (ventral striatum) readout with `tribev2.grids.run_subcortical`
- [ ] Multi-task fine-tune: engagement head on TRIBE's latent space, keeping the brain-prediction loss as a regularizer
- [ ] Per-second "drop-off risk" visualizer synced to video playback

## Project layout

```
src/neuroengage/
  tribe_runner.py   TRIBE v2 wrapper: video → per-second cortical predictions (cached .npz)
  rois.py           HCP-MMP1 network definitions, network time series, pattern shift
  features.py       video-level and per-second features, composite signals
  retention.py      retention curves → per-second hazard and video targets
  modeling.py       grouped CV, creator normalization, feature-set comparison
  pipeline.py       end-to-end train/evaluate → report.md + figure + models
  sensitivity.py    permutation test, repeated CV, flexible-duration baseline, video-source checks
  snapugc.py        SnapUGC label loader + stratified subsampling → manifest
  audio.py          sound features: loudness/silence/onsets/beat + AudioSet tags & embedding (AST)
  parallel.py       one extraction worker per GPU, progress/ETA, merge
  synthetic.py      planted-signal and null synthetic data for demos/tests
  cli.py            neuroengage {demo, extract, audio-extract, merge-shards, timeseries-from-preds, train, train-scores, snapugc-download, snapugc-prepare, score}
notebooks/colab_snapugc.ipynb   Colab: install → smoke test → SnapUGC run on a GPU
notebooks/kaggle_snapugc.ipynb  Kaggle: same, plus background 'Save & Run All' runs
cloud/modal_app.py              Modal: same pipeline, sharded across several GPUs
tests/              62 tests, including signal-recovery and null-control checks
```

## References

- d'Ascoli, S. et al. (2026). *A foundation model of vision, audition, and language for in-silico neuroscience* (TRIBE v2). arXiv:2605.04326. Code: [facebookresearch/tribev2](https://github.com/facebookresearch/tribev2)
- d'Ascoli, S. et al. (2025). *TRIBE: TRImodal Brain Encoder for whole-brain fMRI response prediction*. [arXiv:2507.22229](https://arxiv.org/abs/2507.22229). 1st place, Algonauts 2025.
- Tong, L. C., Acikalin, M. Y., Genevsky, A., Shiv, B., & Knutson, B. (2020). Brain activity forecasts video engagement in an internet attention market. *PNAS*, 117(12), 6936–6941.
- Knutson, B., & Genevsky, A. (2018). Neuroforecasting aggregate choice. *Current Directions in Psychological Science*, 27(2), 110–115.
- Dmochowski, J. P. et al. (2014). Audience preferences are predicted by temporal reliability of neural processing. *Nature Communications*, 5, 4567.
- Falk, E. B., Berkman, E. T., & Lieberman, M. D. (2012). From neural responses to population behavior: neural focus group predicts population-level media effects. *Psychological Science*, 23(5), 439–445.
- Glasser, M. F. et al. (2016). A multi-modal parcellation of human cerebral cortex. *Nature*, 536, 171–178.
