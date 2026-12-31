# Neuro-Engagement Forecasting

**Can a model of the human brain predict which short videos hold attention?**

GitHub: https://github.com/RehanKrish21/Neuro-engagement-forecasts

> **Results in brief:**
> 1. **Brain responses predicted by Meta's TRIBE v2 forecast the hook.** In a pre-registered, independently reviewed test on Snapchat videos, they added significant predictive value beyond metadata for whether viewers stay past the first 5 seconds (gain +0.11 in rank correlation, 95% CI 0.07–0.16; permutation p = 0.005).
> 2. **The AI features TRIBE is built on predict even better.** A CLIP image model frozen in advance reaches ρ = 0.54 on 595 never-used videos (metadata: 0.13). The brain layer's value is **interpretability**, not extra accuracy.
> 3. **Real brain data adds a signal the AI brain model can't:** a reward-region response learned from real fMRI forecasts the hook too, but in the opposite direction to the classic YouTube finding, and mostly through content. This held in a locked test on 595 never-used videos (ρ = −0.29, 95% CI −0.36 to −0.21).
> 4. **What hooks people:** meme-style images, text on screen, a loud first second and early speech hold viewers. Silence, face close-ups and scenic shots lose them. 15 of 17 of these directions replicated on fresh videos.

## The idea

Neuroscience research ("neuroforecasting") has shown that brain activity measured in a small group of people can predict how millions will behave. In Tong et al. (2020, *PNAS*), brain responses to YouTube videos predicted real view counts and watch time better than people's own ratings did. The key signals were rising reward-related activity and falling aversion-related (anterior insula) activity. Those studies need an fMRI scanner.

This project replaces the scanner with **TRIBE v2**, Meta's open AI model that predicts the brain's response to any video, second by second. It then tests, as rigorously as I could make it, whether those *predicted* brain responses forecast real engagement better than simple baselines.

## How it works

1. **Video → predicted brain activity.** TRIBE v2 combines three AI models: V-JEPA 2 (what's on screen), Wav2Vec-BERT (sound) and Llama 3.2 (the meaning of spoken words). Together they predict activity at 20,484 points on the cortex, once per second.
2. **Brain activity → 10 interpretable networks.** The points are grouped into networks linked to:
   - attention and mind-wandering;
   - valuation and aversion;
   - vision, hearing and language.

   Two composite signals are added: an "affect balance" (valuation minus aversion) and an "attention index" (focus minus mind-wandering).
3. **Networks → features.** For each network: the strength of the opening hook (first 5 s), averages, variability, trends and peak timing. That makes 98 features per video, or 28 in a compact set.
4. **Features → engagement predictions.** Ridge regression, scored only on videos the model never saw in training (5-fold cross-validation).
5. **A fair comparison.** Every model is compared against a metadata baseline (video length, title and description), using the same held-out videos and paired bootstrap confidence intervals.

## Results

**Data:** 981 videos from SnapUGC (ECCV 2024), a public dataset of Snapchat videos labelled with real engagement. The outcome is **ECR**, the share of viewers who keep watching past 5 seconds: a "hook" score.

**The pre-registered test.** Before collecting most of the data, I fixed in writing:
- the comparison;
- the outcome;
- the models;
- the sample size (≥ 700 videos);
- the decision rule.

The test is scored only on the 846 videos that weren't used to form the hypothesis.

| On 846 held-out videos | Spearman ρ [95% CI] | Picks the better of two videos |
|---|---|---|
| Metadata (length, title, description) | 0.18 [0.12, 0.25] | 56% |
| Predicted brain features | 0.29 [0.23, 0.36] | 60% |
| **Metadata + brain (pre-registered)** | **0.29 [0.23, 0.36]** | **60%** |

**Verdict: supported.** The gain over metadata is +0.11 [0.07, 0.16].

**Stress tests.** These were added after an independent code review, and the result survived all of them:
- **Shuffled brain features (200×):** p = 0.005.
- **10 different train/test splits:** the gain was positive in 10/10.
- **Not a video-length artefact:** the gain still holds against a baseline that models length non-linearly (+0.12).
- **Not a data-source artefact:** the gain holds both for videos from Snapchat's links (+0.13) and from a mirror copy (+0.11).
- **Fresh videos only:** on the 450 videos never used in any earlier look, the gain is +0.08 [0.02, 0.14].

**Brain features were the stable signal.** Across three data batches they scored ρ = 0.25, 0.29 and 0.29. Metadata swung between 0.09 and 0.40, depending on which videos happened to be downloadable.

**The harder question: does the brain step beat its own inputs?** No, and I report that openly:

| Predictor | Spearman ρ |
|---|---|
| Predicted brain features (98 numbers) | 0.33 |
| Raw audio model (Wav2Vec-BERT) | 0.36 |
| General sound model (AST, trained on AudioSet) | 0.39 |
| Raw video model (V-JEPA 2) | 0.47 |
| **Video + sound models combined** | **0.52** (68% of pairs right) |
| Hand-crafted sound features (loudness, beats, silence) | 0.22 |
| Spoken-language features (Llama 3.2 on transcripts) | 0.13 |

- **What the video looks like matters most**, then what it sounds like. A general sound-recognition model beats a speech model, and adds to the video features.
- **The brain layer keeps most of the signal in far fewer numbers.** It compresses ~22,000 opaque numbers into 98 named, brain-network features that a person can reason about.
- **Hints from the networks** (small effects): a *lower* predicted valuation (mPFC) response during the hook, and more variable attention-network activity, go with better retention.

### Run 4: does putting content into words help? (exploratory, 1,340 videos)

| Predictor | Spearman ρ |
|---|---|
| Spoken words (Llama 3.2 on the transcript) | 0.16 |
| Title meaning | 0.18 |
| On-screen text (OCR) | 0.21–0.23 |
| Metadata baseline | 0.21 |
| Brain features | 0.29 |
| 33 CLIP scene labels ("a close-up of a face", "food"…) | 0.34 |
| CLIP image embedding (a vision model trained with captions) | 0.51 |
| **V-JEPA 2 + CLIP + AudioSet sound model, averaged** | **0.56** (70% of pairs right) |

- **Spoken words don't predict the hook.** Even on the 842 videos that contain speech, spoken-language features (0.23) and the predicted language network (0.20) score about the same as metadata (0.22). On-screen text and titles add little, though titles carried a modest signal in the locked confirmation (below).
- **Seeing *what is shown* through human concepts does.** The two video models learned differently:
  - **V-JEPA 2** learned from video alone, by predicting hidden parts of clips. It groups images by how things look and move.
  - **CLIP** learned from 400 million images paired with their captions, so it groups images by the concepts people have names for: a face, food, a pet, a meme.

  When we use CLIP there are no words involved: it only sees the frames. But language shaped *how* it sees, and that view predicts the hook better (0.51 vs 0.46). A plausible reading: in the first second, viewers decide "what is this, and do I care?", which is a question about concepts.
- **33 readable scene labels beat the 98 brain features** (0.34 vs 0.29). These came from 16 plain descriptions written in advance:
  - a close-up of a face; someone talking to the camera; a group of people; dancing;
  - a baby or child; an animal; food; a vehicle; sports; nature; indoors;
  - a text-heavy screen; a video game; a product; a dark scene; a meme.

  CLIP scores every second of the video against all 16. Averaging over the first 5 seconds gives 16 numbers, averaging over the whole video gives 16 more, and one extra number measures how much the picture changes in the opening: 16 + 16 + 1 = 33. Each number has a plain meaning ("how face-like is the opening"), unlike the thousands of opaque numbers inside CLIP or V-JEPA 2.
- **Next: which labels matter?** Do close-up faces in the first second help? Do text-heavy openings hurt? That gives a "what actually hooks people" table.

*Caveats: these are AI models, not measurements of how the brain sees. The 16 descriptions were my choice, and a longer list could do better. The best combination (0.56) was found after seeing the results.*

### What hooks people? (exploratory, 1,340 videos)

Every interpretable feature of the first 5 seconds (what's shown, text on screen, sound), compared with how many viewers stay. These are associations across videos, not causes.

| Holds viewers | Points of viewers staying* | Loses viewers | Points* |
|---|---|---|---|
| Meme-style images | +22 | Silence in the first 2 s | −12 |
| Text on screen | +11 to +16 | Slow start to speech | −10 |
| Sports | +14 | Face close-ups | −9 |
| A loud first second | +11 | Dark scenes | −9 |
| A video game | +9 | Landscapes | −7 |
| Speech early, laughter | +7 to +8 | Singing, dancing, food, rooms | −5 to −6 |

*Difference in the share of viewers staying past 5 s between videos highest and lowest on the feature.

- **Holding everything else constant,** text on screen, meme-style images, sports and visual change still help, and singing, dancing and early silence still hurt.
- **In one line:** loud, wordy, meme-like, action openings hold viewers; quiet, slow, scenic or performance openings lose them.
- **Second by second:** a lower predicted valuation (medial prefrontal) response from the *second* second on goes with a better hook. But timing detail predicts no better than the opening's average, partly because predicted brain responses are blurred in time.

### Locked confirmation: do the exploratory findings hold on new videos?

The run-4 findings were found by looking, so I froze the trained models before any new data existed (SHA-256 recorded) and wrote down in advance what would confirm or refute each claim. Then I applied them, unchanged, to **595 Snapchat videos never used before**:

| Claim (from runs 3–4) | Verdict | On 595 fresh videos |
|---|---|---|
| CLIP image model beats metadata | ✅ **confirmed** | CLIP **0.54** vs metadata 0.13; gain +0.41 [0.32, 0.50] |
| 33 scene labels beat metadata | ✅ **confirmed** | 0.39; gain +0.26 [0.16, 0.36] |
| The hook directions (meme, text on screen, loud start, early silence…) hold | ✅ **confirmed** | **15 of 17** as predicted (sign test p = 0.001) |
| Sound adds to vision | ⚪ inconclusive | averaging in sound: −0.01 [−0.05, +0.02] |
| Words add nothing beyond metadata | ❌ **refuted** | title meaning +0.10 [0.02, 0.18]; on-screen text +0.08 [−0.03, 0.17] |
| The real-fMRI reward readout goes *against* the hook | ✅ **confirmed** | ρ = **−0.29** [−0.36, −0.21] (exploratory: −0.27) |

**Bottom line:** what the opening *shows* predicts the hook, and the "what hooks people" pattern replicates. Two claims didn't survive: sound adding to vision, and titles adding nothing. Reporting the misses alongside the hits is what makes the hits believable.

**Still running:** three claims about TRIBE's predicted brain responses need TRIBE on all 595 videos (392 done so far). By a rule written down in advance, nothing is scored until every video has been tried.

### Does the brain model match real brains on short clips? (in-sample check)

I compared TRIBE's predictions with real brain scans of 10 people watching 102 three-second clips (the BOLD Moments Dataset).
- **Fit:** where the cortex responds reliably, TRIBE's predictions reach about **60% of the best achievable accuracy**.
- **Clip identification:** from a predicted brain pattern, it picks the right clip out of 101 **17–22% of the time (chance: 1%)**.

**Important limit:** TRIBE was trained on this same dataset, including these clips, so this shows how well it fits clips it has seen. It does not show how it does on new short videos. That test still needs brain data TRIBE wasn't trained on.

### Real brain data: does a reward-region response predict the hook?

TRIBE only predicts the cortex, but the reward signal that forecast YouTube engagement in Tong et al. (2020) comes from the **nucleus accumbens**, deep in the brain. I used public fMRI of 10 people watching 1,102 three-second clips (the BOLD Moments Dataset):

1. **The reward region responds reliably to what a clip shows.** It is partly predictable from the clip's captions (r = 0.32) or images (r = 0.19) on clips the model never saw. It peaked for consumption: drinking, chewing, baking.
2. **I applied the image-based prediction to the 1,340 Snapchat openings.** A predicted reward response forecasts the hook (ρ = −0.27, beating 5,000 readouts trained on shuffled brain data, p = 0.008), and adding this one number lifts metadata from 0.22 to 0.34.
3. **The direction is opposite to the classic finding.** Openings the readout rates as rewarding (face close-ups, food) hold viewers *less* than memes, sports and games.
4. **It held on new videos.** The readout and the claim were fixed in advance, then applied to the 595 never-used videos: ρ = **−0.29** (95% CI −0.36 to −0.21), the same direction and size.
5. **It's mostly content, and a big extrapolation.** Beyond CLIP's scene labels it adds only +0.02, and the scanner clips (everyday events) look very different from Snapchat openings.

**Takeaway:** real brain data contributes a signal the AI brain model can't, but testing "reward → engagement" properly needs brain recordings on short-form videos themselves.

## What I built

- **A Python package and command-line tool (`neuroengage`)** that:
  - extracts TRIBE predictions, plus TRIBE's raw inputs at no extra cost;
  - computes brain-network and audio features;
  - evaluates models with confidence intervals, permutation tests and sensitivity checks;
  - scores new drafts.
- **A cumulative data pipeline on free GPUs.** Kaggle notebooks run for 11 hours in the background on two T4 GPUs at once. Each run carries the previous runs' predictions forward, so the dataset grew from 135 to 531 to 981 videos.
- **A pre-registration** with a public log of every deviation and addition, made before the data that tests it. Interim and final results are kept separate.
- **An independent code review** before the final run. All issues it found were fixed and documented.
- **Recognition features:** CLIP scene labels, OCR of on-screen text and title meaning for every video, plus a speech-only test of spoken-language features.
- **A real-fMRI analysis:** public brain data (OpenNeuro, about 35 GB processed in streaming fashion) turned into reward, salience and valuation readouts. They were validated on held-out clips, transferred to the Snapchat videos, and tested against 5,000 shuffled-brain readouts.
- **68 automated tests** run on every change via GitHub Actions. They include null-data checks: the pipeline must find *nothing* when there's nothing to find.

## Engineering problems solved

- **Fitting a ~2-billion-parameter pipeline on a free 16 GB GPU.** Llama 3.2 loads in half precision straight onto the GPU. An automatic check also compares half- and full-precision brain predictions (r ≥ 0.98 per network) before using the faster mode.
- **Dependency conflicts:**
  - TRIBE pins an older PyTorch, which broke the preinstalled audio library.
  - Kaggle's background runner pre-loads a different numpy.

  The fix: every heavy step runs in its own fresh process.
- **Dead data links.** About two-thirds of the dataset's video links were dead. I found a public mirror, matched videos by ID, and logged each video's source. The final analysis checks that the source doesn't explain the result.
- **That fix exposed a bias.** The first run could only use surviving links, and that subset flattered the metadata baseline (ρ 0.40 vs 0.09 elsewhere). Recovering the dead-link videos revealed it.
- **Silent data bugs caught:**
  - TRIBE's 100-second processing window padded short videos.
  - Numeric-looking IDs changed type on save and reload.
  - Half-written files could crash the analysis.
  - Test copies from the precision check could leak into the main data.
- **Working with real brain data safely:**
  - I checked the brain-data layout before trusting any region averages (the most reliable voxels had to sit in visual cortex, and did).
  - The licensed video clips stayed in a private Kaggle dataset; only small numeric summaries left it.
  - Each test of the real-brain transfer was compared against readouts trained on shuffled brain data.
- **Long jobs on unreliable free hardware.** Runs resume, skip broken videos with a log, use both GPUs, rebuild results if one GPU process dies, and stop cleanly before Kaggle's 12-hour limit.

## Limitations

- **Not a dopamine measurement.** fMRI tracks blood flow. TRIBE's released model covers only the cortex; the real-fMRI analysis adds the nucleus accumbens, but from 10 people watching everyday clips, not social-media videos.
- **Average viewer.** TRIBE predicts a typical brain, not a specific audience.
- **Predicted, not measured.** These are an AI model's guesses about brain activity, not scans.
- **One platform, one outcome.** Snapchat videos, 5-second retention. Generalisation is untested.
- **Correlation, not causation.** A feature that predicts retention isn't necessarily a lever a creator can pull.
- **Non-commercial.** TRIBE v2 is licensed CC BY-NC 4.0. This project's code is MIT-licensed.

## Tech stack

- **Languages and libraries:** Python, PyTorch, Hugging Face Transformers, scikit-learn, pandas, matplotlib.
- **Models:** Meta TRIBE v2 (V-JEPA 2, Wav2Vec-BERT 2.0, Llama 3.2-3B, WhisperX), AST (AudioSet), CLIP, Tesseract OCR.
- **Neuroimaging:** OpenNeuro (BOLD Moments Dataset), nibabel, TemplateFlow / Harvard-Oxford atlas.
- **Infrastructure:** GitHub Actions; Kaggle, Google Colab and Modal for GPU compute.

## Next steps

- **Finish the locked confirmation:** the three TRIBE claims on the 595 fresh videos (one more GPU session).
- **A second dataset** (SMP-Video, a different platform with creator IDs), to test whether these patterns generalise beyond Snapchat.
- **Brain recordings on short-form video:** EEG or fMRI on SnapUGC openings through a university lab, the clean test of "reward response → engagement".
- **A demo:** upload a clip, get a hook score and a second-by-second explanation.

## Suggested page layout

1. **Hero:** the one-line question, the result callout above, and a GitHub button.
2. **The idea:** neuroforecasting in two sentences, with the Tong et al. citation.
3. **How it works:** the five steps as a diagram (the README's mermaid chart can be reused).
4. **Results:**
   - `docs/results/run3_snapugc_ecr.png` and the stress-test list;
   - `docs/results/run4_recognition_comparison.png` for "brain vs its inputs";
   - `analysis/hook_anatomy/what_hooks_people.png` (the most shareable chart);
   - the real-brain table.
5. **What I built / problems solved:** these show judgement and debugging, which is what reviewers look for.
6. **Limitations and ethics.**
7. **Links:** GitHub, the Kaggle notebook, the pre-registration, references.
