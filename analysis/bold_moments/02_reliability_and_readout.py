"""How reliable is each region's group response, and can a clip's content predict it?

1. Reliability: random 5-vs-5 splits of the 10 subjects, Spearman-Brown corrected to
   the reliability of the 10-subject mean (the group signal a neuroforecast uses).
2. Content readout: ridge regression from a clip's content (CLIP text embedding of its
   five human captions) to the group response, trained on the 1,000 training clips and
   scored on the 102 test clips (each seen 10 times, so their responses are the most
   reliable). ``ceiling`` = sqrt(test reliability), the best r a perfect model could reach.
3. Overlap: how much the regions move together, and what is left of the nucleus
   accumbens response after removing the other regions.

Needs ``data/bmd_roi_responses.npz`` (from 01) and the BOLD Moments captions
(``annotations.json`` from OpenNeuro ds005165 derivatives/stimuli_metadata, downloaded
automatically). Uses the same CLIP model as ``neuroengage.recognition``.

    python analysis/bold_moments/02_reliability_and_readout.py
"""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.linear_model import LinearRegression, RidgeCV

HERE = Path(__file__).parent
REGIONS = ["v1", "amygdala", "ains", "nacc", "mpfc"]
ANNOTATIONS = ("https://s3.amazonaws.com/openneuro.org/ds005165/derivatives/stimuli_metadata/"
               "annotations.json?versionId=IoDNNja1PoKRcPw7deIZbOlAxiJy_W3Y")


def group_responses(data, task: str, region: str) -> np.ndarray:
    """(subjects, videos): each subject's response averaged over repetitions."""
    subs = sorted({k.split("__")[0] for k in data.files if k.startswith("sub-")})
    return np.stack([data[f"{s}__{task}__{region}"].mean(axis=1) for s in subs])


def reliability(g: np.ndarray, n_splits: int = 300, seed: int = 0) -> float:
    rng, rs = np.random.default_rng(seed), []
    for _ in range(n_splits):
        p = rng.permutation(len(g))
        h = len(g) // 2
        rs.append(pearsonr(g[p[:h]].mean(0), g[p[h:]].mean(0))[0])
    r = float(np.mean(rs))
    return 2 * r / (1 + r)


def caption_embeddings(annotations: dict, ids: list[str]) -> np.ndarray:
    from neuroengage.recognition import Recognizer

    rec = Recognizer(device="cpu")
    emb = np.stack([rec.embed_text(annotations[i]["text_descriptions"]).mean(0) for i in ids])
    return emb / np.linalg.norm(emb, axis=1, keepdims=True)


def main() -> None:
    data = np.load(HERE / "data" / "bmd_roi_responses.npz")
    ann_path = HERE / "work" / "annotations.json"
    if not ann_path.exists():
        ann_path.parent.mkdir(exist_ok=True)
        urllib.request.urlretrieve(ANNOTATIONS, ann_path)
    ann = json.load(open(ann_path))
    vid_tr, vid_te = [v[3:] for v in data["train__videos"]], [v[3:] for v in data["test__videos"]]
    emb = dict(zip(vid_tr + vid_te, caption_embeddings(ann, vid_tr + vid_te)))
    Xtr, Xte = np.stack([emb[v] for v in vid_tr]), np.stack([emb[v] for v in vid_te])

    rows, test_means = [], {}
    rng = np.random.default_rng(0)
    for region in REGIONS:
        g_tr, g_te = group_responses(data, "train", region), group_responses(data, "test", region)
        y_tr, y_te = g_tr.mean(0), g_te.mean(0)
        test_means[region] = y_te
        pred = RidgeCV(alphas=np.logspace(-2, 4, 25)).fit(Xtr, y_tr).predict(Xte)
        r = pearsonr(pred, y_te)[0]
        null = np.array([pearsonr(pred, rng.permutation(y_te))[0] for _ in range(5000)])
        rel_te = reliability(g_te)
        rows.append({"region": region, "reliability_train (3 views)": reliability(g_tr),
                     "reliability_test (10 views)": rel_te, "caption_readout_r": r,
                     "permutation_p": (1 + np.sum(null >= r)) / (1 + len(null)),
                     "ceiling": np.sqrt(max(rel_te, 0))})
    table = pd.DataFrame(rows).round(4)
    print(table.to_string(index=False))
    te = pd.DataFrame(test_means)
    print("\nCorrelation between regions (102 test clips, 10-subject means):")
    print(te.corr().round(2).to_string())
    others = [r for r in REGIONS if r != "nacc"]
    resid = te["nacc"] - LinearRegression().fit(te[others], te["nacc"]).predict(te[others])
    bal_te = group_responses(data, "test", "nacc") - group_responses(data, "test", "ains")
    print(f"\nNAcc beyond the other regions: residual variance share {resid.var() / te['nacc'].var():.2f}")
    print(f"Affect balance (NAcc - AIns) reliability, test: {reliability(bal_te):.2f}")
    table.to_csv(HERE / "results_reliability_readout.csv", index=False)


if __name__ == "__main__":
    main()
