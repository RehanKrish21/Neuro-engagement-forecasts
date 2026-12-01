"""Real-brain readouts from images, transferred to Snapchat videos and tested against the hook.

1. Readout: ridge regression from a clip's CLIP image embedding (first 3 s, 1 frame/s;
   ``neuroengage embed-clips``) to the real 10-person fMRI response in each region.
   Trained on the 1,000 BOLD Moments training clips, scored on the 102 test clips
   (seen 10 times), with a permutation p-value and the noise ceiling.
2. Transfer: the same readouts applied to the CLIP image embedding of each SnapUGC
   video's opening (``emb__image_hook``, same recipe, first 5 s), giving a *predicted
   real-brain* response per video.
3. Test: does a predicted region response forecast ECR?
   - its rank correlation with ECR (sign tells the direction: Tong et al. found reward
     up, insula down);
   - whether it adds to the metadata baseline (same 5-fold CV + paired bootstrap as
     the main analysis);
   - and how much it shares with the full CLIP embedding, which it is a 1-number
     summary of.
   A domain check reports how similar Snapchat openings are to the BOLD Moments clips
   in CLIP space.

Inputs:
    --bmd-emb   bmd_clip_embeddings.npz   (embed-clips on the BOLD Moments stimuli)
    --features  run4_features.zip or its unzipped folder (recognition/*.npz, manifest.csv,
                work/network_timeseries.parquet)

    python analysis/bold_moments/03_image_readout_to_snapugc.py --bmd-emb ... --features ...
"""

from __future__ import annotations

import argparse
import io
import json
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import RidgeCV

from neuroengage.modeling import evaluate_video_model, pooled_metrics

HERE = Path(__file__).parent
REGIONS = ["nacc", "ains", "amygdala", "mpfc", "v1"]
ANNOTATIONS = ("https://s3.amazonaws.com/openneuro.org/ds005165/derivatives/stimuli_metadata/"
               "annotations.json?versionId=IoDNNja1PoKRcPw7deIZbOlAxiJy_W3Y")


def load_annotations() -> dict:
    path = HERE / "work" / "annotations.json"
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        urllib.request.urlretrieve(ANNOTATIONS, path)
    return json.load(open(path))


def bmd_key(stem: str, by_mit: dict[str, str]) -> str | None:
    """Map a stimulus file name to a BOLD Moments video key ('0001'...'1102')."""
    s = stem.lower().replace("vid_idx", "").replace("vid", "")
    if s.isdigit() and 1 <= int(s) <= 1102:
        return f"{int(s):04d}"
    return by_mit.get(stem)


def group_mean(data, task: str, region: str) -> np.ndarray:
    subs = sorted({k.split("__")[0] for k in data.files if k.startswith("sub-")})
    return np.stack([data[f"{s}__{task}__{region}"].mean(axis=1) for s in subs]).mean(axis=0)


def read_features(path: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(manifest, image-hook embeddings, duration) from run*_features.zip or its folder."""
    def files():
        if path.is_dir():
            for p in path.rglob("*"):
                if p.is_file():
                    yield str(p.relative_to(path)), p.read_bytes
        else:
            z = zipfile.ZipFile(path)
            for n in z.namelist():
                yield n, (lambda n=n: z.read(n))
    manifest, emb, ts = None, {}, None
    for name, read in files():
        if name.endswith("manifest.csv"):
            manifest = pd.read_csv(io.BytesIO(read()), dtype={"video_id": str})
        elif name.startswith("recognition/") and name.endswith(".npz"):
            with np.load(io.BytesIO(read())) as d:
                if "emb__image_hook" in d.files:
                    emb[Path(name).stem] = d["emb__image_hook"]
        elif name.endswith("network_timeseries.parquet"):
            ts = pd.read_parquet(io.BytesIO(read()))
    if manifest is None or not emb:
        raise FileNotFoundError(f"{path} needs manifest.csv and recognition/*.npz")
    E = pd.DataFrame(np.stack(list(emb.values())), index=list(emb))
    dur = (ts.groupby(ts["video_id"].astype(str))["t"].max() + 1).rename("duration_s") if ts is not None else None
    return manifest, E, dur


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bmd-emb", required=True)
    ap.add_argument("--features", default="", help="omit to run only the readout (step 1)")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--n-null", type=int, default=500, help="shuffled-brain readouts for the null")
    args = ap.parse_args()

    # ---- 1. readouts from images -------------------------------------------------------
    ann = load_annotations()
    by_mit = {Path(v["MiT_filename"]).stem: k for k, v in ann.items()}
    e = np.load(args.bmd_emb)
    paths = [str(p) for p in e["paths"]]
    # The stimulus download holds the clips as shown in the scanner (stimuli/train, stimuli/test),
    # a re-encoded copy (mp4_h264) and localizer stimuli. Use the scanner versions; check the copy.
    shown, copy = {}, {}
    for path, stem, vec in zip(paths, e["ids"], e["hook"]):
        key = bmd_key(str(stem), by_mit)
        if key is None or "/localizer/" in path:
            continue
        (copy if "mp4_h264" in path else shown)[key] = vec
    emb = shown or copy
    both = sorted(set(shown) & set(copy))
    if both:
        sims = np.array([shown[k] @ copy[k] / np.linalg.norm(shown[k]) / np.linalg.norm(copy[k]) for k in both])
        print(f"Scanner clips vs re-encoded copies: cosine median {np.median(sims):.4f}, min {sims.min():.4f} "
              f"({len(both)} pairs)")
    print(f"BOLD Moments clips used: {len(emb)} of {len(paths)} files")
    data = np.load(HERE / "data" / "bmd_roi_responses.npz")
    vid_tr = [v[3:] for v in data["train__videos"]]
    vid_te = [v[3:] for v in data["test__videos"]]
    tr = [i for i, v in enumerate(vid_tr) if v in emb]
    te = [i for i, v in enumerate(vid_te) if v in emb]
    Xtr = np.stack([emb[vid_tr[i]] for i in tr])
    Xte = np.stack([emb[vid_te[i]] for i in te])
    y = {r: (group_mean(data, "train", r)[tr], group_mean(data, "test", r)[te]) for r in REGIONS}
    z = lambda a: (a - a.mean()) / a.std()  # noqa: E731
    y["salience (nacc+ains)"] = (z(y["nacc"][0]) + z(y["ains"][0]), z(y["nacc"][1]) + z(y["ains"][1]))
    y["affect_balance (nacc-ains)"] = (z(y["nacc"][0]) - z(y["ains"][0]), z(y["nacc"][1]) - z(y["ains"][1]))
    rng = np.random.default_rng(0)
    models, rows = {}, []
    for region, (ytr, yte) in y.items():
        m = RidgeCV(alphas=np.logspace(-2, 4, 25)).fit(Xtr, ytr)
        p = m.predict(Xte)
        r = pearsonr(p, yte)[0]
        null = np.array([pearsonr(p, rng.permutation(yte))[0] for _ in range(5000)])
        rows.append({"region": region, "image_readout_r": r, "permutation_p": (1 + np.sum(null >= r)) / 5001})
        models[region] = m
    readout = pd.DataFrame(rows)
    print("\n1. Image readout, 102 held-out BOLD Moments clips:")
    print(readout.round(3).to_string(index=False))

    HERE.joinpath("results").mkdir(exist_ok=True)
    readout.to_csv(HERE / "results" / "image_readout.csv", index=False)
    if not args.features:
        return

    # ---- 2. transfer to SnapUGC ---------------------------------------------------------
    manifest, E, dur = read_features(Path(args.features))
    video = manifest[manifest["video_id"].isin(E.index)].copy()
    if dur is not None:
        video = video.drop(columns=[c for c in ("duration_s",) if c in video]).merge(
            dur.reset_index().rename(columns={"index": "video_id"}), on="video_id", how="left")
    if dur is not None:  # the main analysis uses videos TRIBE finished (they have a duration)
        video = video[video["duration_s"].notna()].reset_index(drop=True)
    video = video[video["ecr"].notna()].reset_index(drop=True)
    X = E.loc[video["video_id"]].to_numpy()
    cos_bmd = float((X.mean(0) / np.linalg.norm(X.mean(0))) @ (Xtr.mean(0) / np.linalg.norm(Xtr.mean(0))))
    print(f"\n2. {len(video)} SnapUGC videos. Domain check: cosine between mean CLIP embeddings of "
          f"Snapchat openings and BOLD Moments clips = {cos_bmd:.2f}")
    pred_cols = []
    for region, m in models.items():
        col = f"realbrain:{region}"
        video[col] = m.predict(X)
        pred_cols.append(col)

    # ---- 3. does a predicted real-brain response forecast ECR? -------------------------
    print("\n3. Predicted real-brain response vs ECR (Spearman, 95% bootstrap CI).")
    print(f"   Null: the same readout trained on shuffled brain responses ({args.n_null}x), i.e. a direction in "
          "CLIP space learned from noise; p = share of null |rho| >= observed |rho|.")
    ecr = video["ecr"].to_numpy()
    out = []
    from sklearn.linear_model import Ridge
    for region, col in zip(models, pred_cols):
        x = video[col].to_numpy()
        boots = []
        for _ in range(args.n_boot):
            i = rng.integers(0, len(x), len(x))
            boots.append(spearmanr(x[i], ecr[i]).statistic)
        obs = spearmanr(x, ecr).statistic
        alpha = models[region].alpha_
        null = np.array([spearmanr(Ridge(alpha=alpha).fit(Xtr, rng.permutation(y[region][0])).predict(X), ecr).statistic
                         for _ in range(args.n_null)])
        out.append({"predicted_region": region, "spearman_with_ecr": obs,
                    "ci_lo": np.percentile(boots, 2.5), "ci_hi": np.percentile(boots, 97.5),
                    "null_abs_rho_95pct": np.percentile(np.abs(null), 95),
                    "p_vs_shuffled_brain": (1 + np.sum(np.abs(null) >= abs(obs))) / (1 + len(null))})
    corr = pd.DataFrame(out)
    print(corr.round(3).to_string(index=False))

    base = [c for c in ("duration_s", "title_n_words", "has_description") if c in video]
    sets = {"baseline": base, "realbrain": pred_cols, "baseline+realbrain": base + pred_cols,
            "baseline+realbrain_nacc": base + ["realbrain:nacc"],
            "clip_image (full embedding)": [], "baseline+clip_image": []}
    emb_cols = [f"clip:{j}" for j in range(X.shape[1])]
    video = pd.concat([video.reset_index(drop=True), pd.DataFrame(X, columns=emb_cols)], axis=1)
    sets["clip_image (full embedding)"] = emb_cols
    sets["baseline+clip_image"] = base + emb_cols
    res = evaluate_video_model(video, "ecr", sets, group_col=None, seed=0,
                               set_models={"clip_image (full embedding)": "ridge_wide", "baseline+clip_image": "ridge_wide"})
    pm = pooled_metrics(res.oof_predictions, n_boot=args.n_boot)
    print("\nAdded to the metadata baseline (5-fold CV, pooled out-of-fold Spearman):")
    print(pm[["feature_set", "spearman", "spearman_lo", "spearman_hi", "gain_vs_baseline", "gain_lo", "gain_hi"]]
          .round(3).to_string(index=False))

    corr.to_csv(HERE / "results" / "snapugc_predicted_region_vs_ecr.csv", index=False)
    pm.to_csv(HERE / "results" / "snapugc_realbrain_added_to_baseline.csv", index=False)
    print(f"\nWrote results to {HERE / 'results'}")


if __name__ == "__main__":
    main()
