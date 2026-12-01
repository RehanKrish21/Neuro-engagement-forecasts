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

## Results so far (2026-12-01)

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

## Next step

Train the same readouts on the clips' **images** (CLIP image embeddings, as used for the Snapchat videos in `neuroengage.recognition`). Then apply them to the openings of the 1,340 SnapUGC videos and test whether predicted reward or salience responses forecast ECR.

Two inputs are needed:
- **The BOLD Moments clips.** They are distributed under separate terms of use at boldmomentsdataset.csail.mit.edu, and only the dataset user can agree to those terms.
- **SnapUGC CLIP image embeddings**, from a Kaggle run's `…_features.zip`.

The clips are 3 GB, so they stay on Kaggle in a **private** dataset (they must not be redistributed). There, `neuroengage embed-clips` turns them into a ~2 MB file of CLIP image embeddings, using the same recipe as the Snapchat videos' `emb__image_hook`. Only that file is needed here, and it isn't committed to this repo.

Caption embeddings can't be used for that transfer: CLIP's text and image embeddings occupy different regions of its space (the "modality gap").

## Caveats

- The atlas template (MNI152NLin6Asym) differs slightly from fMRIPrep's MNI152NLin2009cAsym; at 2.5 mm voxels the mismatch is about one voxel.
- The regions are atlas-defined, not Tong et al.'s exact spheres.
- 10 people is a small group. The clips are everyday events (Moments in Time), not social-media videos.
