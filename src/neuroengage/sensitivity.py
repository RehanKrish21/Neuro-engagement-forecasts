"""Sensitivity checks for the pre-registered primary comparison.

Added after an independent code review (2026-11-30); they are reported next to
the primary result and do **not** replace its pre-registered decision rule.

* **Residual-permutation test.** The primary 95% interval comes from a paired
  bootstrap over held-out videos. It treats the out-of-fold predictions as
  fixed, so it ignores variance from model fitting and from the fold split, and
  in simulations with an uninformative baseline it excludes 0 more often than
  5%. This test gives an exact-under-the-null p-value instead. The part of the
  brain features that the (flexible) baseline variables cannot explain is
  shuffled across videos, the brain model is refitted, and the primary gain is
  recomputed, many times. The null hypothesis is "brain features carry nothing
  about the target beyond the baseline variables". The relation between brain
  features and the baseline variables (e.g. duration) is kept intact.
* **Repeated cross-validation.** The primary gain over several fold seeds, so
  one lucky split can't carry the result.
* **Flexible baseline.** Brain features summarise a time series whose length is
  the video's duration, so they can encode duration *non-linearly*, which a
  linear baseline can't. This re-runs the primary comparison against a baseline
  with a spline of duration.
* **Video source.** SnapUGC links are often dead and those videos come from a
  mirror. If link liveness relates to engagement and mirror files differ (e.g.
  re-encoded), video-derived features could pick up the source. Reports the
  target by source, the primary gain within each source, and how well brain
  features predict the source.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, rankdata, spearmanr
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

from .modeling import make_model, pooled_metrics

logger = logging.getLogger(__name__)


def _folds(data: pd.DataFrame, n_splits: int, seed: int, group_col: str | None) -> list:
    """The same folds :func:`neuroengage.modeling.evaluate_video_model` uses."""
    if group_col is None:
        return list(KFold(n_splits=min(n_splits, len(data)), shuffle=True, random_state=seed).split(data))
    groups = data[group_col].to_numpy()
    return list(GroupKFold(n_splits=min(n_splits, len(np.unique(groups)))).split(data, None, groups))


def _oof(X: np.ndarray, y: np.ndarray, folds: list, kind: str = "ridge") -> np.ndarray:
    pred = np.full(len(y), np.nan)
    for tr, te in folds:
        pred[te] = clone(make_model(kind)).fit(X[tr], y[tr]).predict(X[te])
    return pred


def rank_average(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The pre-registered 50/50 rank average (ranks over all videos)."""
    return (rankdata(a) + rankdata(b)) / (2 * len(a))


def primary_gain(y: np.ndarray, base: np.ndarray, brain: np.ndarray, mask: np.ndarray) -> float:
    """Spearman of avg(baseline, brain) minus Spearman of baseline, on ``mask``."""
    avg = rank_average(base, brain)
    return float(spearmanr(y[mask], avg[mask]).statistic - spearmanr(y[mask], base[mask]).statistic)


def flexible_baseline(data: pd.DataFrame, baseline_cols: list[str]) -> np.ndarray:
    """Baseline columns plus a cubic spline and log of ``duration_s`` (if present)."""
    parts = [data[baseline_cols].to_numpy(float)]
    if "duration_s" in data:
        d = data[["duration_s"]].to_numpy(float)
        n_knots = int(min(6, max(3, len(np.unique(d)) // 10)))
        parts.append(SplineTransformer(n_knots=n_knots, degree=3, knots="quantile").fit_transform(d))
        parts.append(np.log1p(np.clip(d, 0, None)))
    return np.hstack(parts)


def residual_permutation_test(
    y: np.ndarray,
    base_X: np.ndarray,
    brain_X: np.ndarray,
    flex_X: np.ndarray,
    folds: list,
    mask: np.ndarray,
    n_perm: int = 200,
    seed: int = 0,
) -> dict:
    """p-value for the primary gain under "brain adds nothing beyond the baseline variables"."""
    base = _oof(base_X, y, folds)
    observed = primary_gain(y, base, _oof(brain_X, y, folds), mask)
    design = np.column_stack([np.ones(len(y)), flex_X])
    coef, *_ = np.linalg.lstsq(design, brain_X, rcond=None)
    fitted = design @ coef
    resid = brain_X - fitted
    rng = np.random.default_rng(seed)
    null = np.array([
        primary_gain(y, base, _oof(fitted + resid[rng.permutation(len(y))], y, folds), mask)
        for _ in range(n_perm)
    ])
    return {
        "observed": observed,
        "p_value": float((1 + np.sum(null >= observed)) / (1 + n_perm)),
        "null_mean": float(null.mean()),
        "null_q95": float(np.quantile(null, 0.95)),
        "n_perm": n_perm,
    }


def repeated_cv_gain(
    data: pd.DataFrame,
    y: np.ndarray,
    base_X: np.ndarray,
    brain_X: np.ndarray,
    mask: np.ndarray,
    n_splits: int,
    seeds: list[int],
    group_col: str | None = None,
) -> np.ndarray:
    gains = []
    for s in seeds:
        folds = _folds(data, n_splits, s, group_col)
        gains.append(primary_gain(y, _oof(base_X, y, folds), _oof(brain_X, y, folds), mask))
    return np.array(gains)


def _source_auc(X: np.ndarray, is_mirror: np.ndarray, seed: int) -> float:
    if min(is_mirror.sum(), (~is_mirror).sum()) < 10:
        return np.nan
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000))
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    prob = cross_val_predict(clf, X, is_mirror, cv=cv, method="predict_proba")[:, 1]
    return float(roc_auc_score(is_mirror, prob))


def run_sensitivity(
    video: pd.DataFrame,
    target_col: str,
    target: str,
    baseline_cols: list[str],
    brain_cols: list[str],
    eval_ids: set[str] | None,
    n_splits: int = 5,
    seed: int = 0,
    group_col: str | None = None,
    n_perm: int = 200,
    cv_repeats: int = 10,
    n_boot: int = 2000,
    sources: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """All checks for one target. ``eval_ids``: the videos the primary test is scored on.

    Returns rows ``check, target, subset, value, lo, hi, p_value, n, note``.
    """
    data = video[video[target_col].notna()].reset_index(drop=True)
    y = data[target_col].to_numpy(float)
    ids = data["video_id"].astype(str).to_numpy()
    mask = np.isin(ids, list(eval_ids)) if eval_ids else np.ones(len(y), bool)
    subset = f"{int(mask.sum())} videos" + (" (confirmatory)" if eval_ids else "")
    base_X = data[baseline_cols].to_numpy(float)
    brain_X = data[brain_cols].to_numpy(float)
    flex_X = flexible_baseline(data, baseline_cols)
    folds = _folds(data, n_splits, seed, group_col)
    rows = []

    def row(check, value, lo=np.nan, hi=np.nan, p=np.nan, n=int(mask.sum()), sub=subset, note=""):
        rows.append({"check": check, "target": target, "subset": sub, "value": value, "lo": lo, "hi": hi,
                     "p_value": p, "n": n, "note": note})

    perm = residual_permutation_test(y, base_X, brain_X, flex_X, folds, mask, n_perm=n_perm, seed=seed)
    row("permutation test: primary gain", perm["observed"], p=perm["p_value"],
        note=f"{n_perm} shuffles; null mean {perm['null_mean']:+.3f}, null 95th pct {perm['null_q95']:+.3f}")

    gains = repeated_cv_gain(data, y, base_X, brain_X, mask, n_splits,
                             [seed + 1 + k for k in range(cv_repeats)], group_col)
    row("repeated CV: primary gain", float(gains.mean()), float(gains.min()), float(gains.max()),
        note=f"{cv_repeats} fold seeds (lo/hi = min/max); positive in {int((gains > 0).sum())}/{cv_repeats}")

    base = _oof(base_X, y, folds)
    brain = _oof(brain_X, y, folds)
    flex = _oof(flex_X, y, folds, "ridge")
    oof = pd.DataFrame({"y_true": y, "pred__baseline_flex": flex,
                        "pred__avg(baseline_flex,brain)": rank_average(flex, brain)})
    pm = pooled_metrics(oof[mask].reset_index(drop=True), baseline="baseline_flex", n_boot=n_boot, seed=seed)
    flex_row = pm.set_index("feature_set").loc["avg(baseline_flex,brain)"]
    row("flexible-duration baseline: gain of avg(baseline_flex,brain)", flex_row["gain_vs_baseline"],
        flex_row["gain_lo"], flex_row["gain_hi"],
        note=f"baseline_flex Spearman {pm.set_index('feature_set').loc['baseline_flex', 'spearman']:.3f}; "
             "duration spline + log duration added to the baseline")

    if sources is not None and len(sources):
        src = dict(zip(sources["video_id"].astype(str), sources["source"]))
        s = np.array([src.get(v, "unknown") for v in ids])
        for name in ("official", "mirror"):
            sel = s == name
            if sel.sum() >= 2:
                row(f"mean target: {name} files", float(y[sel].mean()), n=int(sel.sum()), sub="all videos")
        off, mir = s == "official", s == "mirror"
        if off.sum() >= 5 and mir.sum() >= 5:
            p = mannwhitneyu(y[off], y[mir]).pvalue
            row("target differs by source (Mann-Whitney)", float(y[mir].mean() - y[off].mean()), p=float(p),
                n=int(off.sum() + mir.sum()), sub="all videos", note="value = mirror mean - official mean")
        oof_main = pd.DataFrame({"y_true": y, "pred__baseline": base,
                                 "pred__avg(baseline,brain)": rank_average(base, brain)})
        for name in ("official", "mirror"):
            sel = mask & (s == name)
            if sel.sum() >= 30:
                pm = pooled_metrics(oof_main[sel].reset_index(drop=True), n_boot=n_boot, seed=seed)
                r = pm.set_index("feature_set").loc["avg(baseline,brain)"]
                row(f"primary gain within {name} files", r["gain_vs_baseline"], r["gain_lo"], r["gain_hi"],
                    n=int(sel.sum()), sub=f"{subset}, {name} only")
        known = off | mir
        if known.sum() >= 40:
            for label, X in (("brain", brain_X), ("baseline", base_X)):
                auc = _source_auc(X[known], mir[known], seed)
                row(f"{label} features predict source (AUC)", auc, n=int(known.sum()), sub="all videos",
                    note="0.5 = can't tell official from mirror files")
        if (s == "unknown").all():
            logger.warning("No video in the analysis has a recorded download source")
    return pd.DataFrame(rows)


def report_lines(table: pd.DataFrame, fmt_table) -> list[str]:
    def fmt(x, d=3):
        return "" if pd.isna(x) else f"{x:.{d}f}"

    shown = pd.DataFrame({
        "target": table["target"], "check": table["check"], "subset": table["subset"],
        "value": [fmt(v) for v in table["value"]],
        "range / 95% CI": ["" if pd.isna(lo) else f"[{lo:.3f}, {hi:.3f}]" for lo, hi in zip(table["lo"], table["hi"])],
        "p": [fmt(p, 4) for p in table["p_value"]],
        "n": table["n"], "note": table["note"],
    })
    return [
        "## Sensitivity checks (added after an independent review, 2026-11-30)",
        "",
        "Not part of the pre-registered decision rule. They test whether the primary result survives a "
        "stricter significance test, other fold splits, a baseline that can model duration non-linearly, "
        "and the official-vs-mirror source of each video file. Intervals are paired bootstrap intervals like "
        "the primary ones, which ignore model-refitting variance and can be too narrow, especially in small "
        "subgroups; the permutation p-value is the strictest test here. See `neuroengage/sensitivity.py`.",
        "",
        fmt_table(shown),
        "",
    ]
