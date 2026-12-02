"""Anatomy of the hook: which features of a Snapchat video's opening go with viewers staying past 5 s?

Exploratory, descriptive analysis of run 4's 1,340 SnapUGC videos (ECR = share of
viewers who keep watching past 5 s). No model is tuned here; every number is a rank
correlation across videos, so read them as associations, not causes.

A. "What hooks people": every interpretable feature of the opening —
   * what is shown (CLIP: probability the first 5 s look like each of 16 descriptions,
     and how much the picture changes),
   * on-screen text (OCR at 0.5/2/4 s),
   * sound (AudioSet tags for the first 5 s, loudness, silence, onsets, beat, time to speech),
   * metadata (duration, title length, description).
   For each: Spearman rho with ECR [95% bootstrap CI], the same after controlling for
   video length (partial rank correlation), and the difference in mean ECR between the
   videos in the top and bottom quarter of the feature (percentage points of viewers).
   Benjamini-Hochberg q-values across all features.
B. Second by second: TRIBE's predicted response of each brain network in seconds 0-5,
   and AudioSet speech/music probability in seconds 0-4, vs ECR (partial on length).
   TRIBE outputs are already shifted for the ~5 s blood-flow lag, but the hemodynamic
   response blurs time by several seconds, so brain timing is coarse.
C. Does second-by-second detail of the opening predict better than its average?
   (same 5-fold CV and pooled Spearman as the main analysis)
D. Which features matter on their own? Many overlap (meme openings often carry text),
   so all interpretable features of part A go into one linear model on ranks;
   standardized coefficients with 95% bootstrap CIs.

    python analysis/hook_anatomy/hook_anatomy.py <run4_features.zip>
"""

from __future__ import annotations

import io
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

from neuroengage.modeling import evaluate_video_model, pooled_metrics

HERE = Path(__file__).parent
NETWORKS = ["visual_early", "visual_motion", "face_body", "auditory", "language", "dorsal_attention",
            "ventral_attention", "salience_insula", "valuation_mpfc", "default_mode", "global", "pattern_shift"]


def load(zip_path: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    z = zipfile.ZipFile(zip_path)
    manifest = pd.read_csv(io.BytesIO(z.read("manifest.csv")), dtype={"video_id": str})
    ts = pd.read_parquet(io.BytesIO(z.read("work/network_timeseries.parquet")))
    ts["video_id"] = ts["video_id"].astype(str)
    rows: dict[str, dict] = {}
    for name in z.namelist():
        if not name.endswith(".npz") or not name.startswith(("recognition/", "audio/")):
            continue
        vid = Path(name).stem
        with np.load(io.BytesIO(z.read(name))) as d:
            for k in d.files:
                if not k.startswith("emb"):
                    rows.setdefault(vid, {})[k.split("__", 1)[1]] = float(d[k])
    feats = pd.DataFrame.from_dict(rows, orient="index")
    feats.index.name = "video_id"
    dur = (ts.groupby("video_id")["t"].max() + 1).rename("duration_s")
    video = manifest.merge(dur.reset_index(), on="video_id").merge(feats.reset_index(), on="video_id", how="left")
    video = video[video["ecr"].notna()].reset_index(drop=True)
    return video, ts[ts["video_id"].isin(set(video["video_id"]))]


def partial_spearman(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> float:
    """Rank correlation of x and y after removing a linear effect of rank(z) from both ranks."""
    rx, ry, rz = rankdata(x), rankdata(y), rankdata(z)
    A = np.column_stack([np.ones_like(rz), rz])
    ex = rx - A @ np.linalg.lstsq(A, rx, rcond=None)[0]
    ey = ry - A @ np.linalg.lstsq(A, ry, rcond=None)[0]
    return float(np.corrcoef(ex, ey)[0, 1])


def bh(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, float)
    order = np.argsort(p)
    q = p[order] * len(p) / np.arange(1, len(p) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty_like(q)
    out[order] = np.minimum(q, 1)
    return out


def describe(video: pd.DataFrame, features: dict[str, tuple[str, str]], n_boot: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    y, dur = video["ecr"].to_numpy(), video["duration_s"].to_numpy()
    rows = []
    for col, (group, label) in features.items():
        if col not in video or video[col].nunique() < 2:
            continue
        ok = video[col].notna().to_numpy()
        x, yy, dd = video.loc[ok, col].to_numpy(float), y[ok], dur[ok]
        rho, p = spearmanr(x, yy)
        boots = []
        for _ in range(n_boot):
            i = rng.integers(0, len(x), len(x))
            boots.append(spearmanr(x[i], yy[i]).statistic)
        # top vs bottom quarter by value; when ties make that degenerate (e.g. most videos have no
        # text on screen), "above the bottom group" vs "bottom group" (i.e. present vs absent)
        lo_thr, hi_thr = np.quantile(x, [0.25, 0.75])
        lo = x <= lo_thr
        hi = x >= hi_thr if hi_thr > lo_thr else x > lo_thr
        rows.append({"group": group, "feature": label, "column": col, "n": int(ok.sum()),
                     "rho": rho, "rho_lo": np.nanpercentile(boots, 2.5), "rho_hi": np.nanpercentile(boots, 97.5),
                     "p": p, "rho_controlling_length": partial_spearman(x, yy, dd) if col != "duration_s" else np.nan,
                     "top_vs_bottom_pp": 100 * (yy[hi].mean() - yy[lo].mean()),
                     "n_top": int(hi.sum()), "n_bottom": int(lo.sum())})
    t = pd.DataFrame(rows)
    t["q_bh"] = bh(t["p"].to_numpy())
    return t.sort_values("rho", ascending=False).reset_index(drop=True)


def main() -> None:
    video, ts = load(sys.argv[1])
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    print(f"{len(video)} videos, mean ECR {video['ecr'].mean():.3f}")

    from neuroengage.recognition import SCENE_LABELS
    features: dict[str, tuple[str, str]] = {}
    for k, desc in SCENE_LABELS.items():
        features[f"{k}_hook"] = ("shown", desc)
    features["visual_change_hook"] = ("shown", "how much the picture changes in the first 5 s")
    features |= {
        "ocr_has_text_hook": ("text on screen", "share of opening frames with readable text"),
        "ocr_text_at_start": ("text on screen", "text on screen at 0.5 s"),
        "ocr_words_hook": ("text on screen", "words on screen (average of 0.5/2/4 s)"),
        "ocr_text_area_hook": ("text on screen", "share of the frame covered by text"),
        "tag_speech_hook": ("sound", "speech in the first 5 s"),
        "tag_music_hook": ("sound", "music in the first 5 s"),
        "tag_singing_hook": ("sound", "singing in the first 5 s"),
        "tag_rapping_hook": ("sound", "rapping in the first 5 s"),
        "tag_laughter_hook": ("sound", "laughter in the first 5 s"),
        "tag_sound_effect_hook": ("sound", "sound effects in the first 5 s"),
        "tag_animal_hook": ("sound", "animal sounds in the first 5 s"),
        "time_to_speech_s": ("sound", "seconds until someone speaks"),
        "loud_first1s": ("sound", "loudness of the first second"),
        "silence_frac_first2s": ("sound", "share of the first 2 s that is silent"),
        "onset_rate_hook": ("sound", "sound onsets per second (hits, cuts, syllables)"),
        "beat_strength": ("sound", "strength of a steady beat"),
        "duration_s": ("metadata", "video length"),
        "title_n_words": ("metadata", "words in the title"),
        "has_description": ("metadata", "has a description"),
    }
    table = describe(video, features, n_boot=1000, seed=0)
    table.to_csv(out / "what_hooks_people.csv", index=False)
    show = table.assign(**{"rho [95% CI]": [f"{r:+.2f} [{lo:+.2f}, {hi:+.2f}]" for r, lo, hi in
                                           zip(table.rho, table.rho_lo, table.rho_hi)]})
    print("\nA. What goes with a better hook (sorted by rho; q = false-discovery-adjusted p):")
    print(show[["group", "feature", "rho [95% CI]", "rho_controlling_length", "top_vs_bottom_pp", "n_top", "q_bh"]]
          .round(3).to_string(index=False))

    # B. second by second
    y = video.set_index("video_id")["ecr"]
    dur = video.set_index("video_id")["duration_s"]
    rows = []
    for t in range(6):
        sec = ts[ts["t"] == t].set_index("video_id")
        ids = sec.index.intersection(y.index)
        for net in NETWORKS:
            x = sec.loc[ids, net].to_numpy()
            rows.append({"signal": net, "second": t, "rho_controlling_length":
                         partial_spearman(x, y.loc[ids].to_numpy(), dur.loc[ids].to_numpy()),
                         "p": spearmanr(x, y.loc[ids]).pvalue})
    for kind in ("speech", "music"):
        for t in range(5):
            col = f"tag_{kind}_s{t}"
            ok = video[col].notna()
            rows.append({"signal": f"audio: {kind}", "second": t, "rho_controlling_length":
                         partial_spearman(video.loc[ok, col].to_numpy(), video.loc[ok, "ecr"].to_numpy(),
                                          video.loc[ok, "duration_s"].to_numpy()),
                         "p": spearmanr(video.loc[ok, col], video.loc[ok, "ecr"]).pvalue})
    per_sec = pd.DataFrame(rows)
    per_sec["q_bh"] = bh(per_sec["p"].to_numpy())
    per_sec.to_csv(out / "per_second.csv", index=False)
    print("\nB. Second by second (partial rho with ECR, controlling for length):")
    print(per_sec.pivot(index="signal", columns="second", values="rho_controlling_length").round(2).to_string())

    # C. does per-second detail beat the average of the opening?
    wide = ts[ts["t"] < 5].pivot_table(index="video_id", columns="t", values=NETWORKS)
    wide.columns = [f"{n}__s{t}" for n, t in wide.columns]
    hook_mean = ts[ts["t"] < 5].groupby("video_id")[NETWORKS].mean().add_suffix("__hook5")
    data = video.merge(wide.reset_index(), on="video_id").merge(hook_mean.reset_index(), on="video_id")
    base = ["duration_s", "title_n_words", "has_description"]
    sets = {"baseline": base, "brain: opening average (12)": list(hook_mean.columns),
            "brain: opening second by second (60)": list(wide.columns),
            "baseline + opening average": base + list(hook_mean.columns),
            "baseline + second by second": base + list(wide.columns)}
    res = evaluate_video_model(data, "ecr", sets, group_col=None, seed=0)
    pm = pooled_metrics(res.oof_predictions, n_boot=2000)
    pm.to_csv(out / "per_second_vs_average_cv.csv", index=False)
    head = pooled_metrics(res.oof_predictions[["video_id", "y_true", "pred__brain: opening average (12)",
                                               "pred__brain: opening second by second (60)"]],
                          baseline="brain: opening average (12)", n_boot=2000)
    r = head.set_index("feature_set").loc["brain: opening second by second (60)"]
    print(f"   second by second vs average: gain {r.gain_vs_baseline:+.3f} [{r.gain_lo:+.3f}, {r.gain_hi:+.3f}]")

    # D. joint model on ranks
    cols = [c for c in table["column"] if c in video]
    J = video[cols + ["ecr"]].dropna()
    R = J[cols].rank().to_numpy()
    R = (R - R.mean(0)) / R.std(0)
    yr = rankdata(J["ecr"]); yr = (yr - yr.mean()) / yr.std()
    def fit(idx):
        return np.linalg.lstsq(np.column_stack([np.ones(len(idx)), R[idx]]), yr[idx], rcond=None)[0][1:]
    coef = fit(np.arange(len(J)))
    rng = np.random.default_rng(0)
    boots = np.array([fit(rng.integers(0, len(J), len(J))) for _ in range(1000)])
    joint = pd.DataFrame({"column": cols, "coef": coef, "lo": np.percentile(boots, 2.5, axis=0),
                          "hi": np.percentile(boots, 97.5, axis=0)}).merge(table[["column", "group", "feature"]], on="column")
    joint["clear"] = (joint.lo > 0) | (joint.hi < 0)
    joint = joint.sort_values("coef", ascending=False)
    joint.to_csv(out / "joint_model.csv", index=False)
    print(f"\nD. Joint model on ranks ({len(J)} videos, {len(cols)} features); features whose CI excludes 0:")
    print(joint[joint.clear][["group", "feature", "coef", "lo", "hi"]].round(3).to_string(index=False))
    print("\nC. Predicting ECR from the brain response to the opening (5-fold CV):")
    print(pm[["feature_set", "spearman", "spearman_lo", "spearman_hi", "gain_vs_baseline", "gain_lo", "gain_hi"]]
          .round(3).to_string(index=False))


if __name__ == "__main__":
    main()
