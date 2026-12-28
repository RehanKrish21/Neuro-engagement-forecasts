"""Locked confirmation of the exploratory SnapUGC claims (docs/confirmation_claims.md).

Applies the frozen models (trained on run 4 before any confirmation data existed) unchanged
to SnapUGC videos never used before, and scores the claims exactly as written. The model
file is checked against its SHA-256 before use: any other file is refused.

- Tier A (:func:`run_confirmation`): claims A1-A5, content features only. Scored 2026-12-04.
- Tier B (:func:`run_brain_confirmation`): claims B1-B3, on the same videos, once TRIBE has
  been run on all of them. It reuses Tier A's published predictions for metadata and CLIP.
  Claim B4 (:func:`run_nacc_confirmation`) needs no TRIBE run and is scored separately.
"""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

# scipy / scikit-learn are imported inside run_confirmation: Kaggle's notebook process has an
# older numpy preloaded, so importing them there would crash; keep this module light to import.

DATA = Path(__file__).parent / "data"
FROZEN_PATH = DATA / "frozen_snapugc_models.joblib"
FROZEN_SHA256 = "de324ab9bb967c0d3a5a01e66f45f6058c3bcd1d799c05cd7cb48952cf75a4f3"
USED_IDS_PATH = DATA / "snapugc_used_ids.txt"
# Tier B: the videos Tier A was scored on, with their ECR and Tier A's metadata / CLIP predictions
# (a copy of four columns of docs/results/confirmation/confirmation_predictions.csv, 2026-12-04).
TIER_A_PATH = DATA / "snapugc_confirm_tier_a.csv"
MIN_TIER_B_VIDEOS = 500
# B4: regression targets of the NAcc image readout, and the held-out correlation it reached when it
# was first fitted (analysis/bold_moments/results/image_readout.csv). A refit must reproduce it.
NACC_TARGETS_PATH = DATA / "bmd_nacc_targets.npz"
NACC_READOUT_R = 0.19241916

# A5: the 17 hook directions found on SnapUGC run 4 (docs/preregistration_smpvideo.md); +1 / -1
HOOK_DIRECTIONS = {
    "meme_hook": +1, "ocr_has_text_hook": +1, "ocr_words_hook": +1, "sports_hook": +1,
    "loud_first1s": +1, "tag_speech_hook": +1, "tag_laughter_hook": +1, "visual_change_hook": +1,
    "silence_frac_first2s": -1, "time_to_speech_s": -1, "face_closeup_hook": -1, "dark_hook": -1,
    "nature_hook": -1, "food_hook": -1, "indoors_hook": -1, "tag_singing_hook": -1, "dancing_hook": -1,
}


def used_ids() -> set[str]:
    return {ln.strip() for ln in USED_IDS_PATH.read_text().splitlines() if ln.strip() and not ln.startswith("#")}


def load_frozen(path: str | Path = FROZEN_PATH, sha256: str = FROZEN_SHA256) -> dict:
    """The frozen models, only if the file is byte-for-byte the one recorded before confirmation."""
    import joblib

    digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    if digest != sha256:
        raise ValueError(f"{path} is not the frozen model file (sha256 {digest[:12]}..., expected {sha256[:12]}...)")
    return joblib.load(path)


def build_features(recipe: dict, rec: dict, aud: dict, man_row, brain_row=None) -> np.ndarray:
    """Feature vector for one video, following a frozen recipe (same code that built the training data)."""
    parts = []
    for c in recipe.get("manifest", []):
        parts.append([float(man_row[c])])
    for k in recipe.get("rec_keys", []):
        parts.append(np.ravel(rec[k]))
    for pre in recipe.get("rec_prefix", []):
        parts.append([float(rec[k]) for k in sorted(rec) if k.startswith(pre)])
    for k in recipe.get("aud_keys", []):
        parts.append(np.ravel(aud[k]))
    if recipe.get("brain"):
        parts.append(np.asarray(brain_row, float))
    return np.concatenate([np.asarray(p, float) for p in parts])


def video_duration(path: str | Path) -> float:
    """Length in whole seconds, rounded up, like the number of 1-s rows TRIBE returns."""
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
                       capture_output=True, text=True)
    try:
        return float(np.ceil(float(r.stdout.strip())))
    except ValueError:
        return float("nan")


def _load_dir(d: str | Path) -> dict[str, dict]:
    out = {}
    for f in Path(d).glob("*.npz"):
        try:
            with np.load(f) as z:
                out[f.stem] = {k: z[k] for k in z.files}
        except Exception:
            continue
    return out


def run_confirmation(manifest: pd.DataFrame, rec_dir: str | Path, aud_dir: str | Path,
                     frozen: dict | None = None, n_boot: int = 2000) -> dict:
    """Score claims A1-A5 on new videos. Returns tables and one verdict per claim."""
    from scipy.stats import binomtest, rankdata, spearmanr

    from .modeling import pooled_metrics

    frozen = frozen if frozen is not None else load_frozen()
    man = manifest.copy()
    man["video_id"] = man["video_id"].astype(str)
    leaked = set(man["video_id"]) & set(frozen.get("train_ids", [])) | (set(man["video_id"]) & used_ids())
    if leaked:
        raise ValueError(f"{len(leaked)} confirmation videos were already used before: not a fresh sample")
    if "duration_s" not in man:
        man["duration_s"] = [video_duration(p) for p in man["path"]]
    rec, aud = _load_dir(rec_dir), _load_dir(aud_dir)
    man = man[man["video_id"].isin(rec) & man["video_id"].isin(aud) & man["ecr"].notna()
              & man["duration_s"].notna()].reset_index(drop=True)
    preds = {"video_id": man["video_id"], "y_true": man["ecr"].to_numpy(float)}
    for name, model in frozen["models"].items():
        recipe = frozen["recipes"][name]
        if recipe.get("brain"):
            continue  # Tier B: needs TRIBE
        X = np.stack([build_features(recipe, rec[v], aud[v], row) for v, (_, row) in zip(man["video_id"], man.iterrows())])
        preds[f"pred__{name}"] = model.predict(X)
    oof = pd.DataFrame(preds)
    n = len(oof)
    oof["pred__avg(clip_image,audio_ast)"] = (rankdata(oof["pred__clip_image"]) + rankdata(oof["pred__audio_ast"])) / (2 * n)
    vs_meta = pooled_metrics(oof.drop(columns=["pred__avg(clip_image,audio_ast)"]), baseline="metadata", n_boot=n_boot)
    vs_clip = pooled_metrics(oof[["video_id", "y_true", "pred__clip_image", "pred__avg(clip_image,audio_ast)"]],
                             baseline="clip_image", n_boot=n_boot)
    g = vs_meta.set_index("feature_set")
    a3 = vs_clip.set_index("feature_set").loc["avg(clip_image,audio_ast)"]

    def verdict_gain(row) -> str:
        return "confirmed" if row["gain_lo"] > 0 else "refuted" if row["gain_hi"] <= 0 else "inconclusive"

    verdicts = {
        "A1 CLIP image > metadata": verdict_gain(g.loc["clip_image"]),
        "A2 scene labels > metadata": verdict_gain(g.loc["scene_labels"]),
        "A3 sound adds to vision": verdict_gain(a3),
    }
    beats = [name for name in ("title_meaning", "onscreen_text") if g.loc[name, "gain_lo"] > 0]
    verdicts["A4 words add nothing beyond metadata"] = "refuted" if beats else "confirmed"

    rows = []
    feats = {v: {**{k.split("__", 1)[-1]: float(x) for k, x in rec[v].items() if not k.startswith("emb")},
                 **{k.split("__", 1)[-1]: float(x) for k, x in aud[v].items() if not k.startswith("emb")}}
             for v in man["video_id"]}
    F = pd.DataFrame.from_dict(feats, orient="index").loc[man["video_id"]]
    y = man["ecr"].to_numpy(float)
    for col, sign in HOOK_DIRECTIONS.items():
        rho = spearmanr(F[col], y).statistic if col in F and F[col].nunique() > 1 else np.nan
        rows.append({"feature": col, "predicted": "+" if sign > 0 else "-", "rho": rho,
                     "as_predicted": bool(np.isfinite(rho) and np.sign(rho) == sign)})
    hooks = pd.DataFrame(rows)
    k = int(hooks["as_predicted"].sum())
    p = binomtest(k, len(hooks), 0.5, alternative="greater").pvalue
    verdicts["A5 hook directions replicate"] = "confirmed" if k >= 13 else "refuted" if k <= 8 else "inconclusive"
    return {"n_videos": n, "verdicts": verdicts, "vs_metadata": vs_meta, "sound_adds": vs_clip,
            "hook_directions": hooks, "hook_k": k, "hook_p": p, "predictions": oof}


def report(res: dict) -> str:
    def fmt(df, cols):
        return "\n".join(["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
                         + ["| " + " | ".join(f"{r[c]:.3f}" if isinstance(r[c], float) else str(r[c]) for c in cols) + " |"
                            for _, r in df.iterrows()])
    lines = ["# Locked confirmation, Tier A (docs/confirmation_claims.md)", "",
             f"{res['n_videos']} SnapUGC videos never used before; frozen models applied unchanged (SHA-256 {FROZEN_SHA256[:12]}...).",
             "", "| Claim | Verdict |", "|---|---|"]
    lines += [f"| {c} | **{v}** |" for c, v in res["verdicts"].items()]
    cols = ["feature_set", "spearman", "spearman_lo", "spearman_hi", "gain_vs_baseline", "gain_lo", "gain_hi"]
    lines += ["", "## Frozen models vs metadata", "", fmt(res["vs_metadata"], cols),
              "", "## Does sound add to vision?", "", fmt(res["sound_adds"], cols),
              "", f"## Hook directions: {res['hook_k']}/17 as predicted (one-sided sign test p = {res['hook_p']:.4f})", "",
              fmt(res["hook_directions"], ["feature", "predicted", "rho", "as_predicted"]), ""]
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------------
# Tier B: the brain claims (B1-B4)


def tier_a_table() -> pd.DataFrame:
    """The Tier A videos: ``video_id, y_true (ECR), pred__metadata, pred__clip_image``."""
    return pd.read_csv(TIER_A_PATH, dtype={"video_id": str})


def confirm_ids() -> set[str]:
    return set(tier_a_table()["video_id"])


def fit_nacc_readout(bmd_emb_path: str | Path, targets_path: str | Path | None = None,
                     expected_r: float | str | None = "recorded", tol: float = 2e-3):
    """Refit the nucleus accumbens image readout of ``analysis/bold_moments/03_image_readout_to_snapugc.py``.

    Same recipe: ridge regression (same alpha grid) from each BOLD Moments training clip's CLIP
    image embedding to the group-mean NAcc response, scored on the 102 test clips. Returns
    ``(model, held_out_r, n_train)``. Raises if the held-out correlation differs from
    ``expected_r`` (default: the value recorded when the readout was first fitted) by more than
    ``tol``: a different readout is not the one claim B4 was written about.
    """
    from scipy.stats import pearsonr
    from sklearn.linear_model import RidgeCV

    if expected_r == "recorded":
        expected_r = NACC_READOUT_R
    with np.load(targets_path or NACC_TARGETS_PATH, allow_pickle=False) as t:
        by_mit = dict(zip(t["mit_stems"].tolist(), t["mit_keys"].tolist()))
        train_keys, test_keys = t["train_keys"].tolist(), t["test_keys"].tolist()
        train_y, test_y = t["train_nacc"], t["test_nacc"]

    def key(stem: str) -> str | None:
        s = stem.lower().replace("vid_idx", "").replace("vid", "")
        if s.isdigit() and 1 <= int(s) <= 1102:
            return f"{int(s):04d}"
        return by_mit.get(stem)

    shown, copy = {}, {}
    with np.load(bmd_emb_path, allow_pickle=False) as e:
        for path, stem, vec in zip([str(p) for p in e["paths"]], e["ids"], e["hook"]):
            k = key(str(stem))
            if k is None or "/localizer/" in path:
                continue
            (copy if "mp4_h264" in path else shown)[k] = vec
    emb = shown or copy
    tr = [i for i, v in enumerate(train_keys) if v in emb]
    te = [i for i, v in enumerate(test_keys) if v in emb]
    if len(tr) < 100 or len(te) < 20:
        raise ValueError(f"{bmd_emb_path}: only {len(tr)} training and {len(te)} test clips matched")
    model = RidgeCV(alphas=np.logspace(-2, 4, 25)).fit(np.stack([emb[train_keys[i]] for i in tr]), train_y[tr])
    r = float(pearsonr(model.predict(np.stack([emb[test_keys[i]] for i in te])), test_y[te])[0])
    if expected_r is not None and abs(r - expected_r) > tol:
        raise ValueError(f"The refitted NAcc readout reaches held-out r = {r:.4f}, not the recorded "
                         f"{expected_r:.4f}: not the same readout, so B4 is not scored with it")
    return model, r, len(tr)


def _verdict_positive(lo: float, hi: float) -> str:
    return "confirmed" if lo > 0 else "refuted" if hi <= 0 else "inconclusive"


def run_nacc_confirmation(rec_dir: str | Path, bmd_emb: str | Path, tier_a: pd.DataFrame | None = None,
                          n_boot: int = 2000, min_videos: int | None = None, **readout_kwargs) -> dict:
    """Score claim B4: the real-fMRI nucleus accumbens readout goes *against* the hook.

    Needs no TRIBE run: the readout is applied to the Tier A videos' CLIP image embeddings
    (``rec_dir``, the Tier A recognition features). ``bmd_emb`` holds the CLIP embeddings of the
    BOLD Moments clips, from which the readout is refitted and checked (:func:`fit_nacc_readout`).
    If the readout does not reproduce, or too few videos have an embedding, nothing is scored.
    """
    from .modeling import pooled_metrics

    min_videos = MIN_TIER_B_VIDEOS if min_videos is None else min_videos
    tier = (tier_a if tier_a is not None else tier_a_table()).copy()
    tier["video_id"] = tier["video_id"].astype(str)
    try:
        model, r, n_train = fit_nacc_readout(bmd_emb, **readout_kwargs)
    except Exception as exc:
        return {"scored": False, "reason": str(exc)}
    rec = _load_dir(rec_dir)
    with_emb = tier[[v in rec and "emb__image_hook" in rec[v] for v in tier["video_id"]]]
    if len(with_emb) < min_videos:
        return {"scored": False, "reason": f"only {len(with_emb)} of the {len(tier)} Tier A videos have a CLIP "
                                           f"image embedding (the rule needs {min_videos})"}
    pred = model.predict(np.stack([np.ravel(rec[v]["emb__image_hook"]) for v in with_emb["video_id"]]))
    frame = pd.DataFrame({"video_id": with_emb["video_id"].to_numpy(), "y_true": with_emb["y_true"].to_numpy(),
                          "pred__realbrain_nacc": pred})
    row = pooled_metrics(frame, baseline="realbrain_nacc", n_boot=n_boot).iloc[0]
    lo, hi = float(row["spearman_lo"]), float(row["spearman_hi"])
    return {"scored": True, "verdict": "confirmed" if hi < 0 else "refuted" if lo >= 0 else "inconclusive",
            "n_videos": len(frame), "n_tier_a": len(tier), "spearman": float(row["spearman"]), "ci_lo": lo, "ci_hi": hi,
            "readout_held_out_r": r, "readout_n_train": n_train, "predictions": frame}


def nacc_report(res: dict) -> str:
    head = "# Locked confirmation, claim B4: the real-fMRI reward readout (docs/confirmation_claims.md)"
    if not res["scored"]:
        return "\n".join([head, "", f"**Not scored:** {res['reason']}.", "", "No statistic was computed.", ""])
    return "\n".join([
        head, "", "| Claim | Verdict |", "|---|---|",
        f"| B4 real-fMRI reward readout goes against the hook | **{res['verdict']}** |", "",
        f"Spearman between the predicted nucleus accumbens response and ECR: **{res['spearman']:.3f}** "
        f"[{res['ci_lo']:.3f}, {res['ci_hi']:.3f}] on {res['n_videos']} of the {res['n_tier_a']} Tier A videos "
        "(95% bootstrap interval). Confirmed if the whole interval is below 0; refuted if it is at or above 0.", "",
        f"The readout was refitted from {res['readout_n_train']} BOLD Moments training clips with the original recipe. "
        f"Its held-out r = {res['readout_held_out_r']:.4f} matches the {NACC_READOUT_R:.4f} recorded when it was "
        "first fitted, so it is the same readout.", ""])


def run_brain_confirmation(timeseries: pd.DataFrame, unavailable: set[str] | None = None,
                           subcortical_ts: pd.DataFrame | None = None, frozen: dict | None = None,
                           tier_a: pd.DataFrame | None = None, n_boot: int = 2000, hook_seconds: float = 5.0,
                           min_videos: int = MIN_TIER_B_VIDEOS) -> dict:
    """Score claims B1-B3 once TRIBE has been tried on every Tier A video.

    ``timeseries``: TRIBE network time series of the confirmation videos. ``unavailable``: Tier A
    videos that could not be downloaded again or that TRIBE failed on. While any Tier A video has
    neither a prediction nor an entry in ``unavailable``, nothing is scored (``scored=False``), so
    the claims cannot be looked at early. Claim B4 needs no TRIBE run: :func:`run_nacc_confirmation`.
    """
    from scipy.stats import rankdata, spearmanr

    from .features import video_features
    from .modeling import pooled_metrics

    frozen = frozen if frozen is not None else load_frozen()
    tier = (tier_a if tier_a is not None else tier_a_table()).copy()
    tier["video_id"] = tier["video_id"].astype(str)
    ids = list(tier["video_id"])
    leaked = set(ids) & (set(frozen.get("train_ids", [])) | used_ids())
    if leaked:
        raise ValueError(f"{len(leaked)} confirmation videos were already used before: not a fresh sample")
    ts = timeseries.assign(video_id=timeseries["video_id"].astype(str))
    ts = ts[ts["video_id"].isin(set(ids))]
    cols = list(frozen["brain_cols"])
    vf = video_features(ts, hook_seconds=hook_seconds).set_index("video_id") if len(ts) else pd.DataFrame(columns=cols)
    missing = [c for c in cols if c not in vf.columns]
    if len(vf) and missing:
        raise KeyError(f"The time series lack {len(missing)} of the frozen brain features, e.g. {missing[:3]}")
    have = [v for v in ids if v in vf.index and np.isfinite(vf.loc[v, cols].to_numpy(float)).all()]
    gone = (set(unavailable or ()) & set(ids)) - set(have)
    pending = set(ids) - set(have) - gone
    status = {"n_tier_a": len(ids), "n_with_brain": len(have), "n_unavailable": len(gone), "n_pending": len(pending)}
    if pending:
        return {"scored": False, **status,
                "reason": f"{len(pending)} of the {len(ids)} Tier A videos have not been through TRIBE yet"}
    if len(have) < min_videos:
        return {"scored": False, **status,
                "reason": f"only {len(have)} videos have brain predictions (the rule needs {min_videos})"}

    oof = tier[tier["video_id"].isin(set(have))].reset_index(drop=True)
    n = len(oof)
    oof["pred__brain"] = frozen["models"]["brain"].predict(vf.loc[oof["video_id"], cols].to_numpy(float))
    oof["pred__avg(metadata,brain)"] = (rankdata(oof["pred__metadata"]) + rankdata(oof["pred__brain"])) / (2 * n)
    base = ["video_id", "y_true"]
    alone = pooled_metrics(oof[[*base, "pred__metadata", "pred__brain", "pred__clip_image"]],
                           baseline="metadata", n_boot=n_boot).set_index("feature_set")
    adds = pooled_metrics(oof[[*base, "pred__metadata", "pred__avg(metadata,brain)"]],
                          baseline="metadata", n_boot=n_boot).set_index("feature_set")
    vs_brain = pooled_metrics(oof[[*base, "pred__brain", "pred__clip_image"]],
                              baseline="brain", n_boot=n_boot).set_index("feature_set")
    b1, b2, b3 = alone.loc["brain"], adds.loc["avg(metadata,brain)"], vs_brain.loc["clip_image"]
    verdicts = {
        "B1 predicted brain responses forecast the hook": _verdict_positive(b1["spearman_lo"], b1["spearman_hi"]),
        "B2 brain adds to metadata": _verdict_positive(b2["gain_lo"], b2["gain_hi"]),
        "B3 CLIP image > brain": _verdict_positive(b3["gain_lo"], b3["gain_hi"]),
    }

    sub = None
    if subcortical_ts is not None and len(subcortical_ts):
        from .rois import SUBCORTICAL_COLUMNS

        st = subcortical_ts.assign(video_id=subcortical_ts["video_id"].astype(str))
        sf = video_features(st[st["video_id"].isin(set(have))], hook_seconds=hook_seconds,
                            columns=SUBCORTICAL_COLUMNS).set_index("video_id")
        both = oof[oof["video_id"].isin(sf.index)]
        rows = []
        for c in SUBCORTICAL_COLUMNS:
            row = {"region": c.removeprefix("sub_"), "n_videos": len(both)}
            for stat in ("hook", "mean"):
                rho, p = spearmanr(sf.loc[both["video_id"], f"{c}__{stat}"], both["y_true"])
                row[f"rho_{stat}"], row[f"p_{stat}"] = float(rho), float(p)
            rows.append(row)
        sub = pd.DataFrame(rows) if len(both) >= 30 else None
    return {"scored": True, **status, "n_videos": n, "verdicts": verdicts, "alone": alone.reset_index(),
            "adds_to_metadata": adds.reset_index(), "vs_brain": vs_brain.reset_index(),
            "subcortical": sub, "predictions": oof}


def brain_report(res: dict) -> str:
    head = "# Locked confirmation, Tier B: the brain claims B1-B3 (docs/confirmation_claims.md)"
    counts = (f"{res['n_with_brain']} of the {res['n_tier_a']} Tier A videos have TRIBE predictions, "
              f"{res['n_unavailable']} could not be downloaded again or failed in TRIBE, {res['n_pending']} are still to run.")
    if not res["scored"]:
        return "\n".join([head, "", f"**Not scored yet:** {res['reason']}.", "", counts,
                          "", "No statistic was computed. Run the notebook again with this output attached.", ""])

    def fmt(df, cols):
        def cell(x):
            return f"{x:.3f}" if isinstance(x, float) else str(x)
        return "\n".join(["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
                         + ["| " + " | ".join(cell(r[c]) for c in cols) + " |" for _, r in df.iterrows()])

    cols = ["feature_set", "spearman", "spearman_lo", "spearman_hi", "gain_vs_baseline", "gain_lo", "gain_hi"]
    lines = [head, "", counts, "",
             f"Scored on {res['n_videos']} videos. The frozen brain model (SHA-256 {FROZEN_SHA256[:12]}...) is applied "
             "unchanged; the metadata and CLIP predictions are the ones Tier A published on 2026-12-04.",
             "", "| Claim | Verdict |", "|---|---|"]
    lines += [f"| {c} | **{v}** |" for c, v in res["verdicts"].items()]
    lines += ["", "## B1: each frozen model alone (gains relative to metadata)", "", fmt(res["alone"], cols),
              "", "## B2: does brain add to metadata? (50/50 rank average)", "", fmt(res["adds_to_metadata"], cols),
              "", "## B3: CLIP image vs brain (gain relative to brain)", "", fmt(res["vs_brain"], cols), ""]
    if res["subcortical"] is not None:
        lines += ["## Exploratory, not a locked claim: predicted subcortical regions vs ECR", "",
                  "Plain Spearman correlations of each region's predicted response (TRIBE v2's subcortical "
                  "checkpoint) with ECR; `hook` = first 5 s, `mean` = whole video. Uncorrected p-values. The "
                  "ventricles hold no grey matter and serve as a control.", "",
                  fmt(res["subcortical"], ["region", "n_videos", "rho_hook", "p_hook", "rho_mean", "p_mean"]), ""]
    return "\n".join(lines)
