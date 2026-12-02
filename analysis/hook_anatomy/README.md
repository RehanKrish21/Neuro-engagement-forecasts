# Anatomy of the hook: what goes with viewers staying past 5 seconds?

Exploratory, descriptive analysis of 1,340 SnapUGC videos (run 4). The outcome is **ECR**, the share of viewers who keep watching past 5 s; the average is 49%. Every number is an association across videos, not a cause.

`hook_anatomy.py <run4_features.zip>` writes `results/*.csv`; `plot.py` draws the figures.

## What goes with a better hook

![What hooks people](what_hooks_people.png)

Features of the first 5 seconds, each tested on its own. Only features with false-discovery-adjusted q < 0.05 are shown. "pts" is the difference in the % of viewers who stay, between the videos highest and lowest on that feature: the top vs bottom quarter, or present vs absent when most videos score 0.

- **Openings that hold viewers:**
  - **meme-style images** (+22 pts);
  - **text on screen** (+11 to +16);
  - longer titles (+15);
  - **sports** (+14);
  - a **loud first second** (+11);
  - video games (+9);
  - speech early (+8);
  - laughter (+7);
  - visual change (+9).
- **Openings that lose viewers:**
  - **silence in the first 2 s** (−12);
  - a slow start to speech (−10);
  - **face close-ups** (−9);
  - dark scenes (−9);
  - landscapes (−7);
  - singing (−6);
  - food, rooms and dancing (−5 each).

**Which features matter on their own?** Many of these overlap: meme images usually carry text, for example. All of them went into one model on ranks (`results/joint_model.csv`). Features whose 95% interval excludes 0 there:

| Direction | Feature | Coefficient |
|---|---|---|
| Positive | text on screen | +0.22 |
| Positive | meme-style images | +0.21 |
| Positive | sports | +0.16 |
| Positive | title length | +0.14 |
| Positive | visual change | +0.09 |
| Positive | a product being shown | +0.06 |
| Negative | singing | −0.16 |
| Negative | dancing | −0.13 |
| Negative | silence in the first 2 s | −0.13 |
| Negative | animal sounds | −0.12 |
| Negative | talking to the camera | −0.08 |
| Negative | indoor scenes | −0.07 |

Face close-ups and food drop out once the rest is accounted for.

**In one line:** loud, wordy, meme-like, action openings hold viewers; quiet, slow, scenic or performance openings (singing, dancing) lose them.

## Second by second

![Per second](per_second.png)

These are TRIBE's predicted brain responses, plus AudioSet speech and music, for each second of the opening. All are controlled for video length.

- **The predicted valuation (medial prefrontal) response matters from the second second on.** At 0–1 s its link to the hook is −0.02. From 1 s onward it is −0.17 to −0.20: a lower predicted valuation response goes with a better hook, the network's strongest timing effect.
- **The insula reverses:** it is positive in the first second (+0.11) and negative afterwards.
- **Language, ventral-attention and auditory responses, and speech itself, are positive throughout.** Music is slightly negative.
- **Timing detail adds little to prediction.** Second-by-second brain features (60 numbers) predict the hook about as well as the opening's average (12 numbers): +0.016 [−0.009, +0.040] (`results/per_second_vs_average_cv.csv`). TRIBE's predictions are blurred in time by the slow blood-flow response, so this tests TRIBE's timing as much as the viewers'.

## Caveats

- **These are associations across Snapchat videos, not effects.** Adding text to a video won't necessarily make people stay; videos with text may differ in many other ways, such as creator type.
- **"Title length" is metadata,** probably a proxy for the type of account that posts.
- **The 16 scene descriptions were chosen in advance** (see `neuroengage/recognition.py`), and CLIP's "meme" probability overlaps with text on screen.
- **Results are for one platform** (Snapchat) and one outcome (staying past 5 s).
