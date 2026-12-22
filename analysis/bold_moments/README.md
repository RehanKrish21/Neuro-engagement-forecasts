# Real brain data: reward and salience responses to short clips (BOLD Moments)

**Question.** TRIBE v2 only predicts the *cortex*. The classic neuroforecasting signal for video engagement (Tong et al., 2020, *PNAS*) involves the **nucleus accumbens** (reward, deep in the brain), along with the anterior insula. Can we learn a predictor of real reward-region responses to short clips from public fMRI, and does it forecast the hook (ECR) of Snapchat videos?

**Data.** The [BOLD Moments Dataset](https://doi.org/10.18112/openneuro.ds005165.v1.0.4) (Lahner et al., 2024, *Nature Communications*; CC0):
- 10 people, 3T whole-brain fMRI;
- 1,102 **three-second** clips, close to the 5-second hook ECR measures;
- 1,000 training clips seen 3 times each, and 102 test clips seen 10 times each.

We use the recommended `versionB` betas in MNI152 space. Regions come from the Harvard-Oxford atlas:
- **nucleus accumbens** (NAcc, reward);
- **anterior insula** (AIns);
- **frontal medial cortex** (MPFC, valuation);
- **amygdala**;
- **primary visual cortex** (V1, a positive control).

`data/bmd_roi_responses.npz` holds each person's average response in each region to every clip and viewing (about 1 MB, made by `01_extract_rois.py` from about 35 GB of betas).

## Step 1–2: reliability and content readout (2026-12-01)

`02_reliability_and_readout.py`:

| Region | Reliability of 10-person mean (test clips) | Predicted from the clip's captions: r on 102 held-out clips | Ceiling |
|---|---|---|---|
| V1 (control) | 0.59 | 0.38 (p < 0.001) | 0.77 |
| Amygdala | 0.67 | 0.44 (p < 0.001) | 0.82 |
| Anterior insula | 0.44 | 0.43 (p < 0.001) | 0.66 |
| **Nucleus accumbens** | **0.33** | **0.32 (p < 0.001)** | 0.58 |
| Medial PFC | 0.29 | 0.18 (p = 0.04) | 0.54 |

*Predicted from the clip's captions* means: ridge regression from a CLIP text embedding of the clip's 5 human captions, trained on the 1,000 training clips.

- **The group's reward-region response to a 3-second clip is real and partly predictable from content.** The nucleus accumbens response reaches about half its ceiling. This is the first time this project measures a *deep-brain reward* signal at all; TRIBE can't predict one.
- **But it is mostly shared with the anterior insula** (r = 0.47 between the two regions), not a distinct reward signal. The difference that Tong et al. found predictive (accumbens up, insula down) is **not reliable** here: reliability 0.10, and not predictable from content (r = 0.05). With 10 people and 3-second clips, what can be measured is a general "salience / this matters" response.
- Reliability from only 3 viewings (training clips) is low for NAcc (0.03) and MPFC (0.07). The readout still generalises to the 10-viewing test clips, but it is learned from noisy targets.

## Step 3: real-brain readouts on Snapchat videos (2026-12-02)

`03_image_readout_to_snapugc.py` and `04_null_domain_content.py`. Readouts trained on each clip's **image** (CLIP embedding of its first 3 s, 1 frame/s), using the clips as shown in the scanner.

**Image readouts, 102 held-out clips:**

| Region | r | p |
|---|---|---|
| Amygdala | 0.57 | < 0.001 |
| Visual cortex | 0.39 | < 0.001 |
| Anterior insula | 0.33 | < 0.001 |
| Salience (NAcc + AIns) | 0.27 | 0.002 |
| Medial PFC | 0.20 | 0.02 |
| Nucleus accumbens | 0.19 | 0.03 |
| NAcc − AIns balance | 0.15 | 0.06 |

**Applied to the openings of the 1,340 SnapUGC videos.** The null hypothesis is that the brain-trained direction in CLIP space is no better than readouts trained on 5,000 shuffled brain responses:

| Predicted real-brain response | Spearman with ECR [95% CI] | p vs shuffled-brain readouts |
|---|---|---|
| Nucleus accumbens | **−0.27** [−0.32, −0.22] | 0.008 |
| Salience (NAcc + AIns) | **−0.26** [−0.31, −0.21] | 0.006 |
| Anterior insula | −0.22 [−0.27, −0.17] | 0.016 |
| Amygdala / medial PFC / visual cortex / NAcc − AIns | −0.13 to +0.08 | ≥ 0.15 |

What this means:
- **The reward and salience readouts carry real information about the hook.** They beat directions learned from shuffled brain data. NAcc and salience survive a Holm correction across the 7 regions, narrowly; the insula alone doesn't. One predicted number (NAcc) added to the metadata baseline lifts it from 0.22 to **0.34** (+0.12 [0.07, 0.16]). That's about as much as TRIBE's 98 brain features add.
- **The direction is the opposite of Tong et al.'s reward finding:** a *higher* predicted reward response goes with a *lower* hook rate. The content explains why:
  - In the scanner, real NAcc responses were highest for **consumption** (drinking, chewing, baking), a classic reward pattern.
  - On Snapchat, the readout rates **face close-ups (+0.39) and food (+0.32)** highest, and **sports (−0.44) and memes (−0.39)** lowest.
  - But memes (+0.29) and sports (+0.18) are among the best-retaining openings.
- **It is mostly a content signal.** Beyond the 33 CLIP scene labels, predicted NAcc adds only +0.02 [0.00, 0.04] and salience +0.03 [0.01, 0.05].
- **The transfer is a big extrapolation.** A classifier tells Snapchat openings from the scanner clips with AUC 0.996: the scanner clips are everyday events, with no memes, gameplay or talking heads. And full CLIP (0.52) predicts the hook far better than any one-number brain readout.

**Bottom line:** real fMRI gives a reward signal that TRIBE can't. The reward region responds reliably to what a clip shows, especially consumption. Transferred to Snapchat, it is a real but content-driven predictor of the hook, with the opposite sign to the classic finding. A clean test of "reward response → engagement" on short-form video would need brain data recorded *on short-form videos*.

## Step 5: TRIBE vs real responses to short clips: an in-sample check (2026-12-05)

**Correction (2026-12-22): this is not an independent test.** TRIBE v2 was trained on BOLD Moments itself (`Lahner2024Bold` in its released config), and its train/validation split is by scanner run, not by clip. About 90% of the runs went into training, and each test clip appears in most test runs, so TRIBE had almost certainly seen these clips together with these 10 people's responses to them. The numbers below are therefore an in-sample fit, not evidence that TRIBE generalises to new short clips. An earlier version of this section drew that conclusion; it was wrong.

`05_fsaverage_test_responses.py`, `notebooks/kaggle_bmd_tribe.ipynb` and `06_tribe_validation.py`.
- **Real side:** real cortical responses of the 10 viewers to the 102 test clips, on TRIBE's own surface (fsaverage5). About a third of the cortex responds reliably to these 3-second clips: 6,639 vertices have a group reliability above 0.3.
- **Predicted side:** TRIBE v2 run on the same clips, once as-is and once muted. One clip (1071) failed in the as-is run, so 101 clips are scored.

| | TRIBE as-is (with the clip's sound) | TRIBE muted |
|---|---|---|
| Median r across clips, reliable vertices | 0.42 | **0.47** |
| Median r as a share of the noise ceiling | 56% | **63%** |
| Reliable vertices with r > 0 | 91% | 93% |
| Clip identification, top-1 of 101 (chance 1%) | **22%** | 17% |
| Median rank of the right clip | 5th | 5th |

- **On clips it was trained on, TRIBE reproduces real cortical responses well:** about 60% of what's achievable given the noise in the real data, and the right clip is among its 5 closest matches half the time. That confirms the pipeline lines up (surface, timing, clip matching). It does **not** tell us how TRIBE does on unseen short clips, so it can't rule out that the brain features' modest showing on Snapchat hooks comes partly from TRIBE being weaker on short social videos.
- **Muting helps at 75% of reliable vertices** (median +0.03). That points to the clips having been watched without sound in the scanner, so TRIBE's audio input adds mismatch. Identification is better with sound, though, perhaps because the soundtrack carries information about what is shown.
- **Caveats:**
  - In-sample for TRIBE (see the correction above). A fair test needs short-clip fMRI outside its training data (Algonauts/CNeuroMod, BOLD Moments, Lebel, Wen), for example Spacetop.
  - These are everyday-event clips, not social-media videos, and 10 people.
  - The comparison uses TRIBE's response averaged over each clip's 3 seconds vs a fitted response amplitude per clip.
  - The breakdown by brain network needs the HCP-MMP1 atlas, which isn't reachable from this environment.

## Caveats

- The atlas template (MNI152NLin6Asym) differs slightly from fMRIPrep's MNI152NLin2009cAsym; at 2.5 mm voxels the mismatch is about one voxel.
- The regions are atlas-defined, not Tong et al.'s exact spheres.
- 10 people is a small group. The clips are everyday events (Moments in Time), not social-media videos.
