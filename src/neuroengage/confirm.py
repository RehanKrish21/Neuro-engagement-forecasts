"""Locked confirmation of the exploratory SnapUGC claims (Tier A of docs/confirmation_claims.md).

Applies the frozen models (trained on run 4 before any confirmation data existed) unchanged
to SnapUGC videos never used before, and scores claims A1-A5 exactly as written. The model
file is checked against its SHA-256 before use: any other file is refused.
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
