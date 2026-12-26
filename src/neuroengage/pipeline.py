"""End-to-end training/evaluation: network time series + retention -> report."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .features import second_features, video_features
from .modeling import (
    creator_normalize,
    evaluate_dropoff_model,
    evaluate_video_model,
    fit_final,
    pooled_metrics,
)

# Pre-registered (docs/preregistration.md): the primary comparison is
# PRIMARY_SET vs "baseline" on pooled out-of-fold Spearman for each target.
PRIMARY_SET = "avg(baseline,brain)"
COMPACT_STATS = ("__mean", "__hook")
MIN_CONFIRMATORY = 30


def run1_exploratory_ids() -> set[str]:
    """SnapUGC video IDs analysed in run 1, where the primary comparison was chosen."""
    path = Path(__file__).parent / "data" / "snapugc_run1_ids.txt"
    return {ln.strip() for ln in path.read_text().splitlines() if ln.strip() and not ln.startswith("#")}
from .retention import dropoff_targets, video_targets
from .rois import SUBCORTICAL_COLUMNS, SUBCORTICAL_CONTROL, SUBCORTICAL_PREFIX, SUBCORTICAL_REGIONS
from .sensitivity import report_lines as sensitivity_report
from .sensitivity import run_sensitivity

logger = logging.getLogger(__name__)

VIDEO_TARGETS = ("avg_retention", "hook_retention", "completion")
POSITION_COLS = ["t_frac", "log_t"]


def _str_ids(*frames: pd.DataFrame) -> list[pd.DataFrame]:
    """IDs like 0012 or 12345 must not turn into integers when read from CSV."""
    return [f.assign(video_id=f["video_id"].astype(str)) for f in frames]


def build_tables(
    manifest: pd.DataFrame,
    long_ts: pd.DataFrame,
    retention_per_second: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str], list[str]]:
    """Join features and targets.

    Returns ``(video_table, second_table, video_brain_cols, second_brain_cols)``.
    """
    manifest, long_ts, retention_per_second = _str_ids(manifest, long_ts, retention_per_second)
    vf = video_features(long_ts)
    brain_cols = [c for c in vf.columns if "__" in c]
    vt = video_targets(retention_per_second)
    video = manifest.merge(vf.drop(columns=["duration_s"], errors="ignore"), on="video_id")
    video = video.merge(vt, on="video_id")
    if "duration_s" not in video:
        video = video.merge(vf[["video_id", "duration_s"]], on="video_id")
    for target in VIDEO_TARGETS:
        video[f"{target}__creator_z"] = creator_normalize(video, target).to_numpy()

    sf = second_features(long_ts)
    sec_brain_cols = [c for c in sf.columns if c not in {"video_id", "t", *POSITION_COLS}]
    hz = dropoff_targets(retention_per_second)[["video_id", "t", "hazard"]]
    second = sf.merge(hz, on=["video_id", "t"], how="inner")
    second = second.merge(manifest[["video_id", "creator_id"]], on="video_id")
    return video, second, brain_cols, sec_brain_cols


def run_training(
    manifest: pd.DataFrame,
    long_ts: pd.DataFrame,
    retention_per_second: pd.DataFrame,
    out_dir: str | Path,
    baseline_cols: list[str] | None = None,
    n_splits: int = 5,
    seed: int = 0,
    title: str = "Results",
    note: str = "",
) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    video, second, brain_cols, sec_brain_cols = build_tables(
        manifest, long_ts, retention_per_second
    )
    baseline_cols = [c for c in (baseline_cols or ["duration_s"]) if c in video.columns]
    if not baseline_cols:
        raise ValueError("No baseline columns found in manifest")

    video_sets = {
        "baseline": baseline_cols,
        "brain": brain_cols,
        "baseline+brain": baseline_cols + brain_cols,
    }
    video_summaries = []
    for target in VIDEO_TARGETS:
        res = evaluate_video_model(
            video, f"{target}__creator_z", video_sets, n_splits=n_splits, seed=seed
        )
        video_summaries.append(res.summary.assign(target=target))
        res.oof_predictions.to_csv(out_dir / f"oof_{target}.csv", index=False)
    video_summary = pd.concat(video_summaries, ignore_index=True)
    video_summary.to_csv(out_dir / "video_level_metrics.csv", index=False)

    drop_sets = {"position": POSITION_COLS, "position+brain": POSITION_COLS + sec_brain_cols}
    drop = evaluate_dropoff_model(second, "hazard", drop_sets, n_splits=n_splits, seed=seed)
    drop.summary.to_csv(out_dir / "dropoff_metrics.csv", index=False)
    drop.oof_predictions.to_csv(out_dir / "oof_dropoff.csv", index=False)

    models = {
        "avg_retention": {
            "cols": video_sets["baseline+brain"],
            "model": fit_final(video, "avg_retention__creator_z", video_sets["baseline+brain"], "ridge", seed),
        },
        "dropoff": {
            "cols": drop_sets["position+brain"],
            "model": fit_final(second, "hazard", drop_sets["position+brain"], "hgb", seed),
        },
    }
    joblib.dump(models, out_dir / "models.joblib")

    top = top_coefficients(models["avg_retention"]["model"], models["avg_retention"]["cols"])
    top.to_csv(out_dir / "avg_retention_top_features.csv", index=False)

    fig_path = None
    try:
        from .plots import plot_summary

        fig_path = plot_summary(video_summary, drop.summary, out_dir / "summary.png", title=title)
    except ImportError:
        pass

    info = {
        "n_videos": int(video["video_id"].nunique()),
        "n_creators": int(video["creator_id"].nunique()),
        "n_video_seconds": int(len(second)),
        "baseline_cols": baseline_cols,
        "n_brain_features_video": len(brain_cols),
        "n_brain_features_second": len(sec_brain_cols),
    }
    (out_dir / "run_info.json").write_text(json.dumps(info, indent=2))
    write_report(out_dir, info, video_summary, drop.summary, top, fig_path, title, note)
    return {"video": video_summary, "dropoff": drop.summary, "info": info}


def top_coefficients(ridge_pipeline, cols: list[str], k: int = 12) -> pd.DataFrame:
    """Largest standardized ridge coefficients (direction and size)."""
    coef = ridge_pipeline[-1].coef_
    df = pd.DataFrame({"feature": cols, "std_coef": coef})
    return df.reindex(df["std_coef"].abs().sort_values(ascending=False).index).head(k)


def _fmt(df: pd.DataFrame) -> str:
    df = df.copy()
    for c in df.columns:
        if pd.api.types.is_float_dtype(df[c]):
            df[c] = df[c].map(lambda x: f"{x:.3f}")
    header = "| " + " | ".join(df.columns) + " |"
    sep = "|" + "---|" * len(df.columns)
    rows = ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join([header, sep, *rows])


def write_report(out_dir, info, video_summary, drop_summary, top, fig_path, title, note) -> None:
    v = video_summary[["target", "feature_set", "spearman_mean", "spearman_std", "r2_mean",
                       "spearman_gain_vs_baseline", "folds_better_than_baseline"]]
    d = drop_summary[["feature_set", "within_video_spearman_mean", "within_video_spearman_std",
                      "r2_mean", "within_video_spearman_gain_vs_position"]]
    parts = [f"# {title}", ""]
    if note:
        parts += [note, ""]
    parts += [
        f"{info['n_videos']} videos from {info['n_creators']} creators, "
        f"{info['n_video_seconds']} video-seconds. Grouped cross-validation: "
        "video-level folds hold out whole creators; drop-off folds hold out whole videos.",
        "",
    ]
    if fig_path:
        parts += [f"![summary]({Path(fig_path).name})", ""]
    parts += [
        "## Video-level: within-creator performance",
        "",
        "Targets are z-scored within creator, so the question is \"is this video better "
        "than this creator's usual?\".",
        "",
        _fmt(v),
        "",
        "## Per-second drop-off",
        "",
        "`within_video_spearman`: rank agreement between predicted and actual drop-off "
        "across each held-out video's seconds (first 3 s excluded).",
        "",
        _fmt(d),
        "",
        "## Largest standardized coefficients (avg_retention, baseline+brain ridge)",
        "",
        _fmt(top),
        "",
    ]
    (out_dir / "report.md").write_text("\n".join(parts))


def run_score_training(
    manifest: pd.DataFrame,
    long_ts: pd.DataFrame,
    targets: list[str],
    out_dir: str | Path,
    baseline_cols: list[str] | None = None,
    group_col: str | None = None,
    normalize_within_group: bool = False,
    hook_seconds: float = 3.0,
    n_splits: int = 5,
    seed: int = 0,
    title: str = "Results",
    note: str = "",
    n_boot: int = 2000,
    exploratory_ids: set[str] | None = None,
    raw_features: pd.DataFrame | None = None,
    audio_features: pd.DataFrame | None = None,
    recognition_features: pd.DataFrame | None = None,
    subcortical_ts: pd.DataFrame | None = None,
    vertex_features: dict | None = None,
    sources: pd.DataFrame | None = None,
    precision_info: pd.DataFrame | None = None,
    n_perm: int = 200,
    cv_repeats: int = 10,
) -> dict:
    """Video-level evaluation against per-video scores (no retention curves).

    ``exploratory_ids``: videos already used to choose the analysis (run 1).
    Models still train on them, but the pooled metrics are additionally
    reported on the remaining videos only ("confirmatory"), which is the
    fair test of a comparison chosen after seeing the exploratory data.

    For datasets that report one number per video, such as SnapUGC's NAWP and
    ECR. ``manifest`` holds ``video_id``, the target columns and any baseline
    columns. ``group_col`` (e.g. creator) makes folds hold out whole groups and,
    with ``normalize_within_group``, z-scores targets within group.

    ``raw_features`` (from :func:`neuroengage.tribe_runner.raw_feature_table`)
    adds an exploratory section on the videos that have them: the features
    TRIBE is built on (V-JEPA 2, Wav2Vec-BERT, Llama 3.2) used directly. It
    asks whether TRIBE's brain step adds anything beyond its own inputs.

    ``audio_features`` (from :func:`neuroengage.audio.audio_feature_table`)
    adds an exploratory audio section: interpretable sound descriptors and
    AudioSet tags/embeddings (music, speech timing, beats), alone and combined
    with brain and video features.

    Sensitivity checks for the primary comparison (:mod:`neuroengage.sensitivity`)
    run with ``n_perm`` > 0: a residual-permutation p-value, ``cv_repeats``
    other fold seeds, a flexible-duration baseline and, with ``sources``
    (``video_id, source`` = official/mirror), checks for a video-source confound.
    ``precision_info`` (``video_id, precision``) is summarised in run_info.json.

    ``recognition_features`` (from
    :func:`neuroengage.recognition.recognition_feature_table`) adds an
    exploratory section on content put into words (CLIP scene labels, on-screen
    text, title meaning), and a check of spoken-language features on videos
    that contain speech.

    ``vertex_features`` (from :func:`neuroengage.vertex.load_vertex_features`)
    adds an exploratory section that scores every cortical vertex, not the
    98-number network summary.

    ``subcortical_ts`` (from :func:`neuroengage.tribe_runner.subcortical_from_preds`)
    adds an exploratory section on predicted subcortical responses (accumbens,
    caudate, putamen, amygdala, ...) from TRIBE v2's subcortical checkpoint.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest, long_ts = _str_ids(manifest, long_ts)
    vf = video_features(long_ts, hook_seconds=hook_seconds)
    brain_cols = [c for c in vf.columns if "__" in c]
    dup = [c for c in vf.columns if c in manifest.columns and c != "video_id"]
    video = manifest.merge(vf.drop(columns=dup), on="video_id")
    if video.empty:
        raise ValueError("No overlap between manifest video_ids and the time series")
    missing_t = [t for t in targets if t not in video or video[t].isna().all()]
    if missing_t:
        logger.warning("Skipping targets not in the data: %s", missing_t)
        targets = [t for t in targets if t not in missing_t]
    if not targets:
        raise KeyError(f"None of the targets are in the manifest; columns: {list(manifest.columns)}")
    baseline_cols = [c for c in (baseline_cols or ["duration_s"]) if c in video.columns]
    if not baseline_cols:
        raise ValueError("No baseline columns found")

    compact_cols = [c for c in brain_cols if c.endswith(COMPACT_STATS)]
    sets = {
        "baseline": baseline_cols,
        "brain": brain_cols,
        "brain_compact": compact_cols,
        "baseline+brain": baseline_cols + brain_cols,
        "baseline+brain_compact": baseline_cols + compact_cols,
    }
    ensembles = {
        "avg(baseline,brain)": ("baseline", "brain"),
        "avg(baseline,brain_compact)": ("baseline", "brain_compact"),
    }
    summaries, pooled, fitted, sens = [], [], {}, []
    for target in targets:
        col = target
        if group_col and normalize_within_group:
            col = f"{target}__group_z"
            video[col] = creator_normalize(video, target, creator_col=group_col).to_numpy()
        res = evaluate_video_model(video, col, sets, group_col=group_col, n_splits=n_splits,
                                   seed=seed, ensembles=ensembles)
        summaries.append(res.summary.assign(target=target))
        oof = res.oof_predictions
        pooled.append(pooled_metrics(oof, n_boot=n_boot, seed=seed).assign(target=target, subset="all videos"))
        if exploratory_ids:
            new_oof = oof[~oof["video_id"].astype(str).isin(exploratory_ids)]
            if len(new_oof) >= MIN_CONFIRMATORY:
                pooled.append(pooled_metrics(new_oof.reset_index(drop=True), n_boot=n_boot, seed=seed)
                              .assign(target=target, subset=f"confirmatory: {len(new_oof)} new videos"))
            else:
                logger.warning("Only %d videos outside the exploratory set; confirmatory test needs %d",
                               len(new_oof), MIN_CONFIRMATORY)
        res.oof_predictions.to_csv(out_dir / f"oof_{target}.csv", index=False)
        if n_perm > 0:
            confirm = None
            if exploratory_ids and len(new_oof) >= MIN_CONFIRMATORY:
                confirm = set(new_oof["video_id"].astype(str))
            sens.append(run_sensitivity(video, col, target, baseline_cols, brain_cols, confirm,
                                        n_splits=n_splits, seed=seed, group_col=group_col, n_perm=n_perm,
                                        cv_repeats=cv_repeats, n_boot=n_boot, sources=sources))
        rows = video[video[col].notna()]
        fitted[target] = {
            "cols": sets["baseline+brain"],
            "model": fit_final(rows, col, sets["baseline+brain"], "ridge", seed),
        }
    summary = pd.concat(summaries, ignore_index=True)
    summary.to_csv(out_dir / "video_level_metrics.csv", index=False)
    pooled_df = pd.concat(pooled, ignore_index=True)
    pooled_df.to_csv(out_dir / "pooled_metrics.csv", index=False)
    joblib.dump(fitted, out_dir / "models.joblib")

    tops = []
    for target, m in fitted.items():
        tops.append(top_coefficients(m["model"], m["cols"]).assign(target=target))
    top = pd.concat(tops, ignore_index=True)
    top.to_csv(out_dir / "top_features.csv", index=False)

    fig_path = None
    try:
        from .plots import plot_pooled

        conf = pooled_df[pooled_df["subset"].str.startswith("confirmatory")]
        shown = conf if len(conf) else pooled_df[pooled_df["subset"] == "all videos"]
        sub = shown["subset"].iloc[0]
        fig_path = plot_pooled(shown, out_dir / "summary.png", title=f"{title} ({sub})")
    except ImportError:
        pass

    info = {
        "n_videos": int(len(video)),
        "targets": targets,
        "baseline_cols": baseline_cols,
        "group_col": group_col,
        "hook_seconds": hook_seconds,
        "n_brain_features": len(brain_cols),
        "n_brain_compact_features": len(compact_cols),
        "primary_comparison": f"{PRIMARY_SET} vs baseline",
        "n_exploratory_excluded": int(len(set(video["video_id"]) & set(exploratory_ids or ()))),
    }
    if precision_info is not None and len(precision_info):
        used = precision_info[precision_info["video_id"].astype(str).isin(set(video["video_id"]))]
        info["precision_counts"] = {str(k): int(v) for k, v in used["precision"].value_counts().items()}
    if sources is not None and len(sources):
        used = sources[sources["video_id"].astype(str).isin(set(video["video_id"]))]
        info["source_counts"] = {str(k): int(v) for k, v in used["source"].value_counts().items()}
    sens_section: list[str] = []
    if sens:
        sens_df = pd.concat(sens, ignore_index=True)
        sens_df.to_csv(out_dir / "sensitivity.csv", index=False)
        sens_section = sensitivity_report(sens_df, _fmt)
    (out_dir / "run_info.json").write_text(json.dumps(info, indent=2))

    def ci(lo, hi):
        return [f"[{a:.2f}, {b:.2f}]" for a, b in zip(lo, hi)]

    raw_section: list[str] = []
    if raw_features is not None and len(raw_features):
        raw_section = _raw_comparison(video, raw_features, targets, sets, group_col,
                                      normalize_within_group, n_splits, seed, n_boot, out_dir, ci)
        info["n_videos_with_raw"] = int(video["video_id"].isin(set(raw_features["video_id"])).sum())
        (out_dir / "run_info.json").write_text(json.dumps(info, indent=2))

    audio_section: list[str] = []
    if audio_features is not None and len(audio_features):
        audio_section = _audio_comparison(video, audio_features, raw_features, targets, sets, group_col,
                                          normalize_within_group, n_splits, seed, n_boot, out_dir, ci)
        info["n_videos_with_audio"] = int(video["video_id"].isin(set(audio_features["video_id"].astype(str))).sum())
        (out_dir / "run_info.json").write_text(json.dumps(info, indent=2))

    rec_section: list[str] = []
    if recognition_features is not None and len(recognition_features):
        rec_section = _recognition_comparison(video, recognition_features, raw_features, targets, sets,
                                              group_col, normalize_within_group, n_splits, seed, n_boot,
                                              out_dir, ci)
        info["n_videos_with_recognition"] = int(
            video["video_id"].isin(set(recognition_features["video_id"].astype(str))).sum())
        (out_dir / "run_info.json").write_text(json.dumps(info, indent=2))

    sub_section: list[str] = []
    if subcortical_ts is not None and len(subcortical_ts):
        sub_section = _subcortical_comparison(video, subcortical_ts, targets, sets, group_col,
                                              normalize_within_group, hook_seconds, n_splits, seed, n_boot,
                                              out_dir, ci)
        info["n_videos_with_subcortical"] = int(
            video["video_id"].isin(set(subcortical_ts["video_id"].astype(str))).sum())
        (out_dir / "run_info.json").write_text(json.dumps(info, indent=2))

    vertex_section: list[str] = []
    if vertex_features is not None and len(vertex_features["video_id"]):
        vertex_section = _vertex_comparison(video, vertex_features, raw_features, targets, sets, group_col,
                                            normalize_within_group, hook_seconds, n_splits, seed, n_boot,
                                            out_dir, ci)
        info["n_videos_with_vertex"] = int(
            video["video_id"].isin(set(np.asarray(vertex_features["video_id"], dtype=str))).sum())
        (out_dir / "run_info.json").write_text(json.dumps(info, indent=2))

    pv = pd.DataFrame({
        "subset": pooled_df["subset"],
        "target": pooled_df["target"],
        "feature_set": [f"**{f}** (primary)" if f == PRIMARY_SET else f for f in pooled_df["feature_set"]],
        "spearman": pooled_df["spearman"].round(3),
        "95% CI": ci(pooled_df["spearman_lo"], pooled_df["spearman_hi"]),
        "pairwise_acc": pooled_df["pairwise_acc"].round(3),
        "pairwise 95% CI": ci(pooled_df["pairwise_lo"], pooled_df["pairwise_hi"]),
        "gain_vs_baseline": pooled_df["gain_vs_baseline"].round(3),
        "gain 95% CI": ci(pooled_df["gain_lo"], pooled_df["gain_hi"]),
        "P(gain>0)": pooled_df["p_gain_positive"].round(2),
    })
    v = summary[["target", "feature_set", "spearman_mean", "spearman_std", "r2_mean",
                 "spearman_gain_vs_baseline", "folds_better_than_baseline"]]
    folds = (f"folds hold out whole `{group_col}` groups" if group_col
             else "shuffled K-fold over videos (no creator IDs)")
    parts = [f"# {title}", ""]
    if note:
        parts += [note, ""]
    parts += [
        f"{info['n_videos']} videos, {n_splits}-fold cross-validation, {folds}. "
        f"Baseline: {', '.join(f'`{c}`' for c in baseline_cols)}.",
        "",
    ]
    if fig_path:
        parts += [f"![summary]({Path(fig_path).name})", ""]
    parts += [
        "## Held-out performance (pooled out-of-fold, 95% bootstrap CIs)",
        "",
        f"Pre-registered primary comparison: **{PRIMARY_SET} vs baseline** "
        "(docs/preregistration.md). `pairwise_acc` = share of video pairs ranked in the right "
        "order (0.5 = chance). `brain_compact` = only the `mean` and `hook` statistics of each "
        "brain signal; `avg(a,b)` = fixed 50/50 average of the two models' ranks (nothing fitted). "
        "Gains are paired (same bootstrap resamples). When present, the **confirmatory** rows "
        "exclude the videos used to choose this analysis (run 1) and are the ones that test it.",
        "",
        _fmt(pv),
        "",
        "### Per-fold detail",
        "",
        _fmt(v),
        "",
    ]
    parts += sens_section
    parts += raw_section
    parts += audio_section
    parts += rec_section
    parts += sub_section
    parts += vertex_section
    for target in targets:
        parts += [f"## Largest standardized coefficients: {target} (baseline+brain ridge)", "",
                  _fmt(top[top.target == target].drop(columns="target")), ""]
    (out_dir / "report.md").write_text("\n".join(parts))
    return {"video": summary, "info": info, "pooled": pooled_df}


MIN_RAW_VIDEOS = 50


def _audio_comparison(video, audio_features, raw_features, targets, sets, group_col,
                      normalize_within_group, n_splits, seed, n_boot, out_dir, ci) -> list[str]:
    """Exploratory: dedicated audio features vs (and combined with) brain and video features."""
    audio_features = audio_features.assign(video_id=audio_features["video_id"].astype(str))
    data = video.merge(audio_features, on="video_id")
    raw_cols: list[str] = []
    if raw_features is not None and len(raw_features):
        raw = raw_features.assign(video_id=raw_features["video_id"].astype(str))
        with_raw = data.merge(raw, on="video_id")
        if len(with_raw) >= MIN_RAW_VIDEOS:  # compare against TRIBE's inputs on the same videos
            data = with_raw
            raw_cols = [c for c in raw.columns if c.startswith("raw:")]
    title = "## Audio features (exploratory, added 2026-11-27)"
    if len(data) < MIN_RAW_VIDEOS:
        return [title, "", f"Skipped: only {len(data)} videos have audio features (need {MIN_RAW_VIDEOS}).", ""]
    desc = [c for c in audio_features.columns if c.startswith("aud:") and not c.startswith("aud:tag_")
            and c != "aud:time_to_speech_s"]
    tags = [c for c in audio_features.columns if c.startswith("aud:tag_") or c == "aud:time_to_speech_s"]
    emb = [c for c in audio_features.columns if c.startswith("audemb:")]
    asets = {"baseline": sets["baseline"], "brain": sets["brain"], "audio_descriptors": desc}
    if tags:
        asets["audio_tags"] = tags
        asets["audio_interpretable"] = desc + tags
    if emb:
        asets["audio_ast"] = emb + tags
    interp = asets.get("audio_interpretable", desc)
    asets["brain+audio_interpretable"] = sets["brain"] + interp
    asets["baseline+audio_interpretable"] = sets["baseline"] + interp
    raw_audio = [c for c in raw_cols if c.startswith("raw:audio:")]
    raw_video = [c for c in raw_cols if c.startswith("raw:video:")]
    if raw_audio:
        asets["raw_audio (Wav2Vec-BERT)"] = raw_audio
    if raw_video:
        asets["raw_video"] = raw_video
        if emb:
            asets["raw_video+audio_ast"] = raw_video + emb + tags
    set_models = {k: "ridge_wide" for k in asets if k.startswith(("raw", "audio_ast"))}
    ensembles = {}
    if raw_video and emb:
        ensembles["avg(raw_video,audio_ast)"] = ("raw_video", "audio_ast")
    if emb:
        ensembles["avg(brain,audio_ast)"] = ("brain", "audio_ast")
    tables = []
    for target in targets:
        col = target
        if group_col and normalize_within_group:
            col = f"{target}__group_z"
            data[col] = creator_normalize(data, target, creator_col=group_col).to_numpy()
        res = evaluate_video_model(data, col, asets, group_col=group_col, n_splits=n_splits, seed=seed,
                                   ensembles=ensembles, set_models=set_models)
        res.oof_predictions.to_csv(out_dir / f"oof_audio_{target}.csv", index=False)
        tables.append(pooled_metrics(res.oof_predictions, baseline="baseline", n_boot=n_boot, seed=seed)
                      .assign(target=target))
    t = pd.concat(tables, ignore_index=True)
    t.to_csv(out_dir / "audio_comparison_metrics.csv", index=False)
    try:
        from .plots import plot_pooled

        plot_pooled(t.assign(subset="audio"), out_dir / "audio_comparison.png",
                    title=f"Audio features vs brain and video ({len(data)} videos)")
    except ImportError:
        pass
    tv = pd.DataFrame({
        "target": t["target"], "feature_set": t["feature_set"],
        "spearman": t["spearman"].round(3), "95% CI": ci(t["spearman_lo"], t["spearman_hi"]),
        "pairwise_acc": t["pairwise_acc"].round(3), "pairwise 95% CI": ci(t["pairwise_lo"], t["pairwise_hi"]),
        "gain_vs_baseline": t["gain_vs_baseline"].round(3), "gain 95% CI": ci(t["gain_lo"], t["gain_hi"]),
        "P(gain>0)": t["p_gain_positive"].round(2),
    })
    return [
        title,
        "",
        f"{len(data)} videos{' (those with raw features too)' if raw_cols else ''}. "
        f"`audio_descriptors` ({len(desc)}): loudness, silence, sound onsets, beat strength/tempo and "
        f"brightness, focused on the first 5 s. `audio_tags` ({len(tags)}): AudioSet probabilities "
        "(speech, music, singing, rapping, laughter, sound effects, animals, silence) for the first 5 s, "
        "second by second for speech and music, and for the whole video, plus time to first speech. "
        f"`audio_ast` adds AST's general-audio embedding ({len(emb)} numbers). Gains are relative to the "
        "metadata baseline. Not part of the pre-registered primary test.",
        "",
        "![audio comparison](audio_comparison.png)",
        "",
        _fmt(tv),
        "",
    ]


def _compare(data, targets, fsets, group_col, normalize_within_group, n_splits, seed, n_boot,
             ensembles=None, set_models=None, oof_name=None, out_dir=None) -> pd.DataFrame:
    """Pooled metrics (gains vs ``baseline``) of several feature sets on ``data``."""
    tables = []
    for target in targets:
        col = target
        if group_col and normalize_within_group:
            col = f"{target}__group_z"
            data[col] = creator_normalize(data, target, creator_col=group_col).to_numpy()
        res = evaluate_video_model(data, col, fsets, group_col=group_col, n_splits=n_splits, seed=seed,
                                   ensembles=ensembles, set_models=set_models)
        if oof_name and out_dir is not None:
            res.oof_predictions.to_csv(Path(out_dir) / f"oof_{oof_name}_{target}.csv", index=False)
        tables.append(pooled_metrics(res.oof_predictions, baseline="baseline", n_boot=n_boot, seed=seed)
                      .assign(target=target))
    return pd.concat(tables, ignore_index=True)


def _metrics_view(t: pd.DataFrame, ci) -> pd.DataFrame:
    return pd.DataFrame({
        "target": t["target"], "feature_set": t["feature_set"],
        "spearman": t["spearman"].round(3), "95% CI": ci(t["spearman_lo"], t["spearman_hi"]),
        "pairwise_acc": t["pairwise_acc"].round(3), "pairwise 95% CI": ci(t["pairwise_lo"], t["pairwise_hi"]),
        "gain_vs_baseline": t["gain_vs_baseline"].round(3), "gain 95% CI": ci(t["gain_lo"], t["gain_hi"]),
        "P(gain>0)": t["p_gain_positive"].round(2),
    })


def _recognition_comparison(video, rec_features, raw_features, targets, sets, group_col,
                            normalize_within_group, n_splits, seed, n_boot, out_dir, ci) -> list[str]:
    """Exploratory: content put into words (CLIP labels, on-screen text, title) + spoken language on speech videos."""
    title = "## Recognition features: content put into words (exploratory, added 2026-12-01)"
    rec = rec_features.assign(video_id=rec_features["video_id"].astype(str))
    data = video.merge(rec, on="video_id")
    raw_cols: list[str] = []
    if raw_features is not None and len(raw_features):
        raw = raw_features.assign(video_id=raw_features["video_id"].astype(str))
        with_raw = data.merge(raw, on="video_id")
        if len(with_raw) >= MIN_RAW_VIDEOS:  # compare against TRIBE's inputs on the same videos
            data, raw_cols = with_raw, [c for c in raw.columns if c.startswith("raw:")]
    if len(data) < MIN_RAW_VIDEOS:
        return [title, "", f"Skipped: only {len(data)} videos have recognition features (need {MIN_RAW_VIDEOS}).", ""]
    labels = [c for c in rec.columns if c.startswith("rec:") and not c.startswith(("rec:ocr_", "rec:has_"))]
    ocr = [c for c in rec.columns if c.startswith("rec:ocr_")] + ["rec:has_ocr_text"]
    emb = {k: [c for c in rec.columns if c.startswith(f"recemb:{k}:")] for k in ("image_hook", "image_mean", "ocr", "title")}
    fsets = {"baseline": sets["baseline"], "brain": sets["brain"], "scene_labels": labels, "onscreen_text": ocr,
             "onscreen_text_meaning": ocr + emb["ocr"], "title_meaning": emb["title"] + ["rec:has_title_text"],
             "recognition_interpretable": labels + ocr, "brain+recognition_interpretable": sets["brain"] + labels + ocr,
             "clip_image": emb["image_hook"] + emb["image_mean"] + labels}
    raw_video = [c for c in raw_cols if c.startswith("raw:video:")]
    raw_text = [c for c in raw_cols if c.startswith("raw:text:")]
    ensembles = {}
    if raw_video:
        fsets["raw_video"] = raw_video
        fsets["raw_video+clip_image"] = raw_video + fsets["clip_image"]
        ensembles["avg(raw_video,clip_image)"] = ("raw_video", "clip_image")
    if raw_text:
        fsets["raw_text (speech, Llama 3.2)"] = raw_text
    fsets = {k: v for k, v in fsets.items() if v}
    wide = ("onscreen_text_meaning", "title_meaning", "clip_image", "raw")
    set_models = {k: "ridge_wide" for k in fsets if k.startswith(wide)}
    t = _compare(data, targets, fsets, group_col, normalize_within_group, n_splits, seed, n_boot,
                 ensembles, set_models, "recognition", out_dir)
    t.to_csv(out_dir / "recognition_comparison_metrics.csv", index=False)
    try:
        from .plots import plot_pooled

        plot_pooled(t.assign(subset="recognition"), out_dir / "recognition_comparison.png",
                    title=f"Content put into words vs brain and video ({len(data)} videos)")
    except ImportError:
        pass
    parts = [
        title, "",
        f"{len(data)} videos{' (those with raw features too)' if raw_cols else ''}. `scene_labels` ({len(labels)}): "
        "CLIP zero-shot probabilities that the opening (first 5 s) and the whole video show each of "
        f"{len(labels) // 2} plain-language descriptions (face close-up, food, animal, text-heavy, ...), plus "
        "how much the picture changes in the opening. `onscreen_text` (6): Tesseract OCR at 0.5, 2 and 4 s: "
        "words, text area, how early text appears. `onscreen_text_meaning` adds a CLIP text embedding of what "
        "the text says; `title_meaning` embeds the title. `clip_image` = CLIP image embeddings + labels. Gains "
        "are relative to the metadata baseline. Not part of the pre-registered test.", "",
        "![recognition comparison](recognition_comparison.png)", "", _fmt(_metrics_view(t, ci)), "",
    ]
    # Spoken language, where there is any: TRIBE's text input only exists when someone speaks.
    speech_col = "raw:text:present"
    if speech_col in data:
        speech = data[data[speech_col] > 0.5].reset_index(drop=True)
        lang = [c for c in sets["brain"] if c.startswith("language__")]
        if len(speech) >= MIN_RAW_VIDEOS and raw_text:
            ssets = {"baseline": sets["baseline"], "brain": sets["brain"], "brain_language_network": lang,
                     "raw_text (speech, Llama 3.2)": [c for c in raw_text if c != speech_col],
                     "raw_audio": [c for c in raw_cols if c.startswith("raw:audio:")], "raw_video": raw_video}
            ssets = {k: v for k, v in ssets.items() if v}
            st = _compare(speech, targets, ssets, group_col, normalize_within_group, n_splits, seed, n_boot,
                          set_models={k: "ridge_wide" for k in ssets if k.startswith("raw")})
            st.to_csv(out_dir / "speech_only_metrics.csv", index=False)
            parts += [
                "### Spoken language, on videos with speech only", "",
                f"{len(speech)} of {len(data)} videos have a speech transcript (TRIBE's language input is empty "
                "for the rest, which dilutes language features in the full sample). Models are trained and "
                "tested on these videos only. `brain_language_network` = the predicted language-network "
                f"features ({len(lang)}).", "", _fmt(_metrics_view(st, ci)), "",
            ]
        else:
            parts += [f"Speech-only check skipped: {len(speech)} videos with speech (need {MIN_RAW_VIDEOS}).", ""]
    return parts


def _subcortical_comparison(video, sub_ts, targets, sets, group_col, normalize_within_group, hook_seconds,
                            n_splits, seed, n_boot, out_dir, ci) -> list[str]:
    """Exploratory: predicted subcortical responses (TRIBE v2's subcortical checkpoint)."""
    from scipy.stats import spearmanr

    title = "## Predicted subcortical responses (exploratory, added 2026-12-26)"
    sub_ts = sub_ts.assign(video_id=sub_ts["video_id"].astype(str))
    sf = video_features(sub_ts, hook_seconds=hook_seconds, columns=SUBCORTICAL_COLUMNS).drop(columns="duration_s")
    data = video.merge(sf, on="video_id")
    if len(data) < MIN_RAW_VIDEOS:
        return [title, "", f"Skipped: only {len(data)} videos have subcortical predictions "
                f"(need {MIN_RAW_VIDEOS}).", ""]
    control = f"{SUBCORTICAL_PREFIX}{SUBCORTICAL_CONTROL}__"
    all_cols = [c for c in sf.columns if "__" in c]
    region_cols = [c for c in all_cols if not c.startswith(control)]
    acc = [c for c in region_cols if c.startswith(f"{SUBCORTICAL_PREFIX}accumbens__")]
    fsets = {"baseline": sets["baseline"], "brain": sets["brain"], "subcortical": region_cols,
             "accumbens_only": acc, "ventricles (control)": [c for c in all_cols if c.startswith(control)],
             "brain+subcortical": sets["brain"] + region_cols,
             "baseline+subcortical": sets["baseline"] + region_cols}
    ensembles = {"avg(baseline,subcortical)": ("baseline", "subcortical"),
                 "avg(baseline,brain)": ("baseline", "brain"),
                 "avg(baseline,brain+subcortical)": ("baseline", "brain+subcortical")}
    t = _compare(data, targets, fsets, group_col, normalize_within_group, n_splits, seed, n_boot,
                 ensembles, None, "subcortical", out_dir)
    t.to_csv(out_dir / "subcortical_comparison_metrics.csv", index=False)
    try:
        from .plots import plot_pooled

        plot_pooled(t.assign(subset="subcortical"), out_dir / "subcortical_comparison.png",
                    title=f"Predicted subcortical responses ({len(data)} videos)")
    except ImportError:
        pass
    # Plain correlations of each region's opening and whole-video response with each target.
    rows = []
    for target in targets:
        for region in (*SUBCORTICAL_REGIONS, SUBCORTICAL_CONTROL):
            row = {"target": target, "region": region}
            for stat in ("hook", "mean"):
                rho, p = spearmanr(data[f"{SUBCORTICAL_PREFIX}{region}__{stat}"], data[target], nan_policy="omit")
                row[f"rho_{stat}"], row[f"p_{stat}"] = round(float(rho), 3), float(f"{p:.2g}")
            rows.append(row)
    corr = pd.DataFrame(rows)
    corr.to_csv(out_dir / "subcortical_region_correlations.csv", index=False)
    return [
        title, "",
        f"{len(data)} videos with predictions from Meta's subcortical TRIBE v2 checkpoint (8,808 voxels of the "
        f"Harvard-Oxford subcortical atlas). `subcortical` ({len(region_cols)}): the same seven summaries as the "
        f"cortical networks, for {', '.join(SUBCORTICAL_REGIONS)} (left and right pooled). `accumbens_only`: the "
        "nucleus accumbens alone, the region whose measured response forecast video engagement in Tong et al. "
        "(2020). `ventricles (control)`: the checkpoint also predicts the fluid-filled lateral ventricles, which "
        "hold no grey matter; if they predict as well as the real regions, the subcortical output is mostly a "
        "re-expression of the model's shared inputs. Gains are relative to the metadata baseline. Not part of "
        "the pre-registered test.", "",
        "![subcortical comparison](subcortical_comparison.png)", "", _fmt(_metrics_view(t, ci)), "",
        "### Region by region", "",
        f"Spearman correlation of each region's predicted response with the outcome: `hook` = first "
        f"{hook_seconds:g} s, `mean` = whole video. Uncorrected p-values, {len(rows)} rows.", "",
        _fmt(corr), "",
    ]


def _vertex_comparison(video, feats, raw_features, targets, sets, group_col, normalize_within_group,
                       hook_seconds, n_splits, seed, n_boot, out_dir, ci) -> list[str]:
    """Exploratory: every cortical vertex vs the 98-number network summary (and vs TRIBE's inputs)."""
    from .vertex import AREA_PREFIX, PREFIX, vertex_frame

    title = "## Vertex-level brain predictions (exploratory, added 2026-12-26)"
    saved_hook = feats.get("hook_seconds")
    if saved_hook is not None and abs(saved_hook - hook_seconds) > 1e-6:
        return [title, "", f"Skipped: the vertex summaries use a {saved_hook:g} s opening window but this report "
                f"uses {hook_seconds:g} s. Re-run `vertex-features --hook-seconds {hook_seconds:g}`.", ""]
    frame = vertex_frame(feats)
    data = video.merge(frame, on="video_id")
    if len(data) < MIN_RAW_VIDEOS:
        return [title, "", f"Skipped: only {len(data)} videos have vertex summaries (need {MIN_RAW_VIDEOS}).", ""]
    vtx = [c for c in frame.columns if c.startswith(PREFIX)]
    areas = [c for c in frame.columns if c.startswith(AREA_PREFIX)]
    compact = [c for c in sets["brain"] if c.endswith(COMPACT_STATS)]
    k = len(sets["brain"])
    pca = f"pca{k}_ridge"
    fsets = {"baseline": sets["baseline"], "brain": sets["brain"], "networks (mean+hook)": compact}
    models = {"baseline": "ridge", "brain": "ridge", "networks (mean+hook)": "ridge"}
    if areas:
        fsets["areas (mean+hook)"], models["areas (mean+hook)"] = areas, "ridge_full"
    fsets["vertices (mean+hook)"], models["vertices (mean+hook)"] = vtx, "ridge_full"
    if len(data) * (n_splits - 1) // n_splits > k < len(vtx):
        fsets[f"vertices, {k} components"], models[f"vertices, {k} components"] = vtx, pca
    ensembles = {"avg(baseline,brain)": ("baseline", "brain"),
                 "avg(baseline,vertices)": ("baseline", "vertices (mean+hook)")}

    def run(d, fs, ms, ens, reference, name):
        tables = []
        for target in targets:
            col = target
            if group_col and normalize_within_group:
                col = f"{target}__group_z"
                d[col] = creator_normalize(d, target, creator_col=group_col).to_numpy()
            res = evaluate_video_model(d, col, fs, group_col=group_col, n_splits=n_splits, seed=seed,
                                       ensembles=ens, set_models=ms)
            res.oof_predictions.to_csv(out_dir / f"oof_{name}_{target}.csv", index=False)
            tables.append(pooled_metrics(res.oof_predictions, baseline=reference, n_boot=n_boot, seed=seed)
                          .assign(target=target))
        return pd.concat(tables, ignore_index=True)

    def view(t, reference):
        v = _metrics_view(t, ci)
        return v.rename(columns={"gain_vs_baseline": f"gain_vs_{reference}"})

    t = run(data, fsets, models, ensembles, "brain", "vertex")
    t.to_csv(out_dir / "vertex_comparison_metrics.csv", index=False)
    try:
        from .plots import plot_pooled

        plot_pooled(t.assign(subset="vertex"), out_dir / "vertex_comparison.png",
                    title=f"All cortical vertices vs the network summary ({len(data)} videos)")
    except ImportError:
        pass
    n_vertices = len(vtx) // 2
    parts = [
        title, "",
        f"{len(data)} videos. `brain` ({k}): the network summary used everywhere else in this report. "
        f"`networks (mean+hook)` ({len(compact)}): the same networks with only the whole-video mean and the mean "
        f"of the first {hook_seconds:g} s. "
        + (f"`areas (mean+hook)` ({len(areas)}): the same two summaries for each of {len(areas) // 2} "
           "HCP-MMP1 cortical areas. " if areas else "")
        + f"`vertices (mean+hook)` ({len(vtx):,}): the same two summaries for each of TRIBE's {n_vertices:,} "
        "cortical vertices, with a ridge model whose shrinkage is tuned inside each training fold. "
        + (f"`vertices, {k} components`: the vertex summaries compressed to {k} principal components fitted inside "
           "each training fold, so the model has as many inputs as `brain`. " if pca in models.values() else "")
        + "Gains are relative to `brain`. Not part of the pre-registered test.", "",
        "**How to read it (written before the first run).** If the vertex rows score about the same as `brain`, "
        "the network summary is not what loses information, and the gap to TRIBE's raw inputs comes from TRIBE's "
        "output itself. If they score clearly higher, the summary was the bottleneck. A higher vertex score still "
        "would not show that the information is brain-specific: TRIBE's last layer is linear, so thousands of "
        "vertices can re-express the model's internal features.", "",
        "![vertex comparison](vertex_comparison.png)", "", _fmt(view(t, "brain")), "",
    ]
    if raw_features is not None and len(raw_features):
        raw = raw_features.assign(video_id=raw_features["video_id"].astype(str))
        raw_cols = [c for c in raw.columns if c.startswith("raw:")]
        with_raw = data.merge(raw[["video_id", *raw_cols]], on="video_id")
        if len(with_raw) >= MIN_RAW_VIDEOS and raw_cols:
            keep = [n for n in fsets if n != "baseline" and not n.startswith("networks")]
            rsets = {"raw": raw_cols, **{n: fsets[n] for n in keep}}
            rmodels = {"raw": "ridge_wide", **{n: models[n] for n in keep}}
            rt = run(with_raw, rsets, rmodels, {"avg(raw,vertices)": ("raw", "vertices (mean+hook)"),
                                                "avg(raw,brain)": ("raw", "brain")}, "raw", "vertex_vs_raw")
            rt.to_csv(out_dir / "vertex_vs_raw_metrics.csv", index=False)
            parts += [
                "### Against TRIBE's own inputs", "",
                f"The {len(with_raw)} of these videos that also have saved raw inputs (`raw`, {len(raw_cols):,} "
                "numbers, as in the raw-feature section). Gains are relative to `raw`.", "",
                _fmt(view(rt, "raw")), "",
            ]
    return parts


def _raw_comparison(video, raw_features, targets, sets, group_col, normalize_within_group,
                    n_splits, seed, n_boot, out_dir, ci) -> list[str]:
    """Exploratory: TRIBE's input features vs its predicted brain responses."""
    raw_features = raw_features.assign(video_id=raw_features["video_id"].astype(str))
    data = video.merge(raw_features, on="video_id")
    if len(data) < MIN_RAW_VIDEOS:
        logger.warning("Raw-feature comparison skipped: %d videos have raw features (need %d)",
                       len(data), MIN_RAW_VIDEOS)
        return ["## Raw-feature baseline (exploratory)", "",
                f"Skipped: only {len(data)} videos have saved raw features (need {MIN_RAW_VIDEOS}). "
                "Videos predicted before version 0.8.0 have none.", ""]
    raw_cols = [c for c in raw_features.columns if c.startswith("raw:")]
    by_mod = {}
    for c in raw_cols:
        by_mod.setdefault(c.split(":")[1], []).append(c)
    rsets = {"raw": raw_cols, **{f"raw_{m}": cols for m, cols in sorted(by_mod.items())},
             "brain": sets["brain"], "baseline": sets["baseline"]}
    set_models = {k: "ridge_wide" for k in rsets if k.startswith("raw")}
    ensembles = {"avg(raw,brain)": ("raw", "brain")}
    tables = []
    for target in targets:
        col = target
        if group_col and normalize_within_group:
            col = f"{target}__group_z"
            data[col] = creator_normalize(data, target, creator_col=group_col).to_numpy()
        res = evaluate_video_model(data, col, rsets, group_col=group_col, n_splits=n_splits, seed=seed,
                                   ensembles=ensembles, set_models=set_models)
        res.oof_predictions.to_csv(out_dir / f"oof_raw_{target}.csv", index=False)
        tables.append(pooled_metrics(res.oof_predictions, baseline="raw", n_boot=n_boot, seed=seed)
                      .assign(target=target))
    t = pd.concat(tables, ignore_index=True)
    t.to_csv(out_dir / "raw_comparison_metrics.csv", index=False)
    try:
        from .plots import plot_pooled

        plot_pooled(t.assign(subset="raw"), out_dir / "raw_comparison.png",
                    title=f"Brain features vs TRIBE's raw inputs ({len(data)} videos)")
    except ImportError:
        pass
    tv = pd.DataFrame({
        "target": t["target"], "feature_set": t["feature_set"],
        "spearman": t["spearman"].round(3), "95% CI": ci(t["spearman_lo"], t["spearman_hi"]),
        "pairwise_acc": t["pairwise_acc"].round(3), "pairwise 95% CI": ci(t["pairwise_lo"], t["pairwise_hi"]),
        "gain_vs_raw": t["gain_vs_baseline"].round(3), "gain 95% CI": ci(t["gain_lo"], t["gain_hi"]),
        "P(gain>0)": t["p_gain_positive"].round(2),
    })
    dims = ", ".join(f"{m}: {len(c)}" for m, c in sorted(by_mod.items()))
    return [
        "## Raw-feature baseline (exploratory, added 2026-11-24)",
        "",
        f"{len(data)} videos with saved raw features. `raw` = the features TRIBE itself is built on "
        f"(V-JEPA 2 video, Wav2Vec-BERT audio, Llama 3.2 text: whole-video and first-5-s averages; "
        f"dimensions {dims}), fed to a ridge model with strong regularisation. Gains are relative to "
        "`raw`: does TRIBE's predicted brain activity add anything beyond its own inputs? Not part of "
        "the pre-registered primary test.",
        "",
        "![raw comparison](raw_comparison.png)",
        "",
        _fmt(tv),
        "",
    ]
