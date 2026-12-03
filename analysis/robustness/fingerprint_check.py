"""Robustness check 1: do high-dimensional features win by recognising creators ("fingerprinting")?

SnapUGC has no creator IDs, so one creator's videos can sit in both training and test
folds. Look-alike videos (same room/face/template, likely the same creator) are grouped by
clustering CLIP image embeddings or AST audio embeddings (average linkage, cosine
distance thresholds), and every feature set is re-scored with folds that hold out whole
groups. A feature set that relies on recognising creators loses more than the others.

Caveat: grouping in CLIP space also removes CLIP's most similar training examples, so
CLIP-based groups penalise CLIP somewhat even without creator leakage; groups built from
*audio* similarity are the cross-check.

    python analysis/robustness/fingerprint_check.py <run4_features.zip>
"""

from __future__ import annotations

import io
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering

from neuroengage.features import video_features
from neuroengage.modeling import evaluate_video_model, pooled_metrics

HERE = Path(__file__).parent


def load(zip_path: str):
    z = zipfile.ZipFile(zip_path)
    man = pd.read_csv(io.BytesIO(z.read("manifest.csv")), dtype={"video_id": str})
    ts = pd.read_parquet(io.BytesIO(z.read("work/network_timeseries.parquet")))
    ts["video_id"] = ts["video_id"].astype(str)
    rec, aud = {}, {}
    for n in z.namelist():
        if not n.endswith(".npz"):
            continue
        vid = Path(n).stem
        with np.load(io.BytesIO(z.read(n))) as d:
            row = {k: d[k] for k in d.files}
        (rec if n.startswith("recognition/") else aud if n.startswith("audio/") else {})[vid] = row
    vf = video_features(ts, hook_seconds=5)
    video = man.merge(vf.drop(columns=[c for c in vf.columns if c in man.columns and c != "video_id"]), on="video_id")
    video = video[video["video_id"].isin(rec) & video["video_id"].isin(aud) & video["ecr"].notna()].reset_index(drop=True)
    brain = [c for c in vf.columns if "__" in c]
    clip = np.stack([np.r_[rec[v]["emb__image_hook"], rec[v]["emb__image_mean"]] for v in video.video_id])
    labels = np.stack([[float(rec[v][k]) for k in sorted(rec[v]) if k.startswith("lab__")] for v in video.video_id])
    ast_ = np.stack([np.r_[aud[v]["emb__hook"], aud[v]["emb__mean"]] for v in video.video_id])
    clip_cols = [f"clip:{i}" for i in range(clip.shape[1])]
    lab_cols = [f"lab:{i}" for i in range(labels.shape[1])]
    ast_cols = [f"ast:{i}" for i in range(ast_.shape[1])]
    video = pd.concat([video, pd.DataFrame(clip, columns=clip_cols), pd.DataFrame(labels, columns=lab_cols),
                       pd.DataFrame(ast_, columns=ast_cols)], axis=1)
    img_mean = np.stack([rec[v]["emb__image_mean"] for v in video.video_id])
    aud_mean = np.stack([aud[v]["emb__mean"] for v in video.video_id])
    sets = {"baseline": ["duration_s", "title_n_words", "has_description"], "brain": brain,
            "scene_labels": lab_cols, "clip_image": clip_cols + lab_cols, "audio_ast": ast_cols}
    return video, sets, img_mean, aud_mean


def clusters(emb: np.ndarray, threshold: float) -> np.ndarray:
    return AgglomerativeClustering(n_clusters=None, metric="cosine", linkage="average",
                                   distance_threshold=threshold).fit_predict(emb)


def main() -> None:
    video, sets, img, aud = load(sys.argv[1])
    wide = {"clip_image": "ridge_wide", "audio_ast": "ridge_wide"}
    schemes = {"random 5-fold": None}
    for space, emb in (("image", img), ("audio", aud)):
        for t in (0.10, 0.20, 0.30):
            g = clusters(emb, t)
            sizes = np.bincount(g)
            name = f"{space} look-alikes held out (cos dist < {t:.2f})"
            video[name] = g
            schemes[name] = name
            print(f"{name}: {len(sizes)} groups, largest {sizes.max()}, {np.mean(sizes[g] > 1):.0%} of videos share a group")
    rows = []
    for scheme, col in schemes.items():
        res = evaluate_video_model(video, "ecr", sets, group_col=col, seed=0, set_models=wide)
        pm = pooled_metrics(res.oof_predictions, n_boot=500).assign(scheme=scheme)
        rows.append(pm)
    t = pd.concat(rows, ignore_index=True)
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    t.to_csv(out / "fingerprint_check.csv", index=False)
    piv = t.pivot(index="scheme", columns="feature_set", values="spearman")[list(sets)]
    piv = piv.loc[list(schemes)]
    print(f"\n{len(video)} videos. Pooled out-of-fold Spearman with ECR under each fold scheme:")
    print(piv.round(3).to_string())
    print("\nDrop vs random folds:")
    print((piv - piv.loc["random 5-fold"]).round(3).to_string())


if __name__ == "__main__":
    main()
