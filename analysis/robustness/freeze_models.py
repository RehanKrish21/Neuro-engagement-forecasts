"""Freeze the exploratory SnapUGC models before any confirmation data exists (check 3).

Trains each model on all run-4 videos and saves them with a SHA-256 checksum, which is
quoted in docs/confirmation_claims.md. The confirmation analysis later applies these exact
files, unchanged, to SnapUGC videos never used before.

    python analysis/robustness/freeze_models.py <run4_features.zip>
"""

from __future__ import annotations

import hashlib
import io
import sys
import zipfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone

from neuroengage.features import video_features
from neuroengage.modeling import make_model

HERE = Path(__file__).parent

# Feature recipes, by key in the per-video .npz files written by recognition-extract / audio-extract
RECIPES = {
    "metadata": {"manifest": ["duration_s", "title_n_words", "has_description"], "model": "ridge"},
    "scene_labels": {"rec_prefix": ["lab__"], "model": "ridge"},
    "clip_image": {"rec_keys": ["emb__image_hook", "emb__image_mean"], "rec_prefix": ["lab__"], "model": "ridge_wide"},
    "onscreen_text": {"rec_prefix": ["ocr__ocr_", "ocr__has_ocr_text"], "model": "ridge"},
    "title_meaning": {"rec_keys": ["emb__title"], "rec_prefix": ["ocr__has_title_text"], "model": "ridge_wide"},
    "audio_ast": {"aud_keys": ["emb__hook", "emb__mean"], "model": "ridge_wide"},
    "brain": {"brain": True, "model": "ridge"},
}


def build(recipe: dict, row_rec: dict, row_aud: dict, row_man: pd.Series, row_brain: pd.Series | None) -> np.ndarray:
    parts = []
    for c in recipe.get("manifest", []):
        parts.append([float(row_man[c])])
    for k in recipe.get("rec_keys", []):
        parts.append(np.ravel(row_rec[k]))
    for pre in recipe.get("rec_prefix", []):
        parts.append([float(row_rec[k]) for k in sorted(row_rec) if k.startswith(pre)])
    for k in recipe.get("aud_keys", []):
        parts.append(np.ravel(row_aud[k]))
    if recipe.get("brain"):
        parts.append(row_brain.to_numpy(float))
    return np.concatenate([np.asarray(p, float) for p in parts])


def main() -> None:
    z = zipfile.ZipFile(sys.argv[1])
    man = pd.read_csv(io.BytesIO(z.read("manifest.csv")), dtype={"video_id": str}).set_index("video_id")
    ts = pd.read_parquet(io.BytesIO(z.read("work/network_timeseries.parquet")))
    ts["video_id"] = ts["video_id"].astype(str)
    vf = video_features(ts, hook_seconds=5).set_index("video_id")
    brain_cols = [c for c in vf.columns if "__" in c]
    man = man.join(vf[["duration_s"]], how="inner")
    rec, aud = {}, {}
    for n in z.namelist():
        if n.endswith(".npz") and n.startswith(("recognition/", "audio/")):
            with np.load(io.BytesIO(z.read(n))) as d:
                (rec if n.startswith("recognition/") else aud)[Path(n).stem] = {k: d[k] for k in d.files}
    ids = [v for v in man.index if v in rec and v in aud and pd.notna(man.loc[v, "ecr"])]
    y = man.loc[ids, "ecr"].to_numpy(float)
    frozen = {"trained_on": "SnapUGC run 4 (seed 0): " + str(len(ids)) + " videos", "recipes": RECIPES,
              "brain_cols": brain_cols, "models": {}}
    for name, recipe in RECIPES.items():
        X = np.stack([build(recipe, rec[v], aud[v], man.loc[v], vf.loc[v, brain_cols]) for v in ids])
        frozen["models"][name] = clone(make_model(recipe["model"])).fit(X, y)
        print(f"{name}: {X.shape[1]} features")
    frozen["train_ids"] = ids
    path = HERE / "frozen_models.joblib"
    joblib.dump(frozen, path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    (HERE / "frozen_models.sha256").write_text(f"{digest}  frozen_models.joblib\n")
    print(f"saved {path} ({path.stat().st_size / 1e6:.1f} MB), sha256 {digest}")


if __name__ == "__main__":
    main()
