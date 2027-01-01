"""Command line: ``neuroengage {demo,extract,audio-extract,recognition-extract,embed-clips,merge-shards,timeseries-from-preds,train,train-scores,snapugc-download,snapugc-prepare,smp-prepare,smp-fetch,confirm-snapugc,score}``."""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import joblib
import pandas as pd

from .features import second_features, video_features
from .retention import resample_to_seconds
from .tribe_runner import SUBCORTICAL_CHECKPOINT, load_table


SYNTHETIC_NOTE = (
    "> **Synthetic data.** These numbers show the pipeline recovers a signal "
    "planted by `neuroengage.synthetic`. They are not evidence that TRIBE v2 "
    "predicts real engagement."
)


def _demo(args) -> None:
    from .pipeline import run_score_training, run_training
    from .synthetic import make_dataset, make_score_dataset

    kwargs = {"beta_engagement": 0.0, "beta_aversion": 0.0} if args.null else {}
    kind = "NULL synthetic data (no planted signal)" if args.null else "synthetic data"
    if args.snapugc:
        manifest, ts = make_score_dataset(seed=args.seed, **kwargs)
        run_score_training(
            manifest, ts, ["nawp", "ecr"], args.out, baseline_cols=["duration_s"],
            hook_seconds=5, seed=args.seed,
            title=f"SnapUGC-style demo on {kind}", note=SYNTHETIC_NOTE,
        )
    else:
        manifest, ts, ret = make_dataset(seed=args.seed, **kwargs)
        run_training(
            manifest, ts, ret, args.out,
            baseline_cols=["duration_s", "log_followers", "post_hour"],
            seed=args.seed, title=f"Pipeline demo on {kind}", note=SYNTHETIC_NOTE,
        )
    print(f"Wrote {args.out}/report.md")


def _snapugc_prepare(args) -> None:
    from .snapugc import build_manifest, done_ids, load_labels

    _refuse_restart(args)
    overrides = {k: v for k, v in (("nawp", args.nawp_col), ("ecr", args.ecr_col)) if v}
    labels = load_labels(args.labels, id_col=args.id_col or None, target_cols=overrides)
    excluded = _excluded(getattr(args, "exclude_ids", ""))
    if excluded:
        labels = labels[~labels["video_id"].isin(excluded)]
    only = _only(getattr(args, "only_ids", ""))
    if only is not None:
        labels = labels[labels["video_id"].isin(only)]
    manifest = build_manifest(labels, args.videos_dir, n=args.n, seed=args.seed,
                              include_ids=done_ids(args.done_dir))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(args.out, index=False)
    print(f"Wrote {len(manifest)} videos to {args.out}")


def _only(spec: str) -> set[str] | None:
    """IDs to restrict to: 'snapugc-confirm' (the Tier A confirmation videos) or a file with one ID per line."""
    if not spec:
        return None
    if spec == "snapugc-confirm":
        from .confirm import confirm_ids

        return confirm_ids()
    return {ln.strip() for ln in Path(spec).read_text().splitlines() if ln.strip() and not ln.startswith("#")}


def _refuse_restart(args) -> None:
    """Stage B of the locked confirmation runs over several sessions. A later session that finds no
    predictions from the earlier ones would start again from video 1, so it is stopped here: this
    check lives in the package, so it also protects a notebook copy that was not re-imported."""
    import os

    from .snapugc import done_ids

    if getattr(args, "only_ids", "") != "snapugc-confirm" or not args.done_dir:
        return
    if getattr(args, "first_session", False) or os.environ.get("NEUROENGAGE_FIRST_SESSION") == "1":
        return
    from .confirm import confirm_ids

    if not done_ids(args.done_dir) & confirm_ids():
        raise SystemExit(
            "❌ No brain predictions from an earlier session were found, so this session would start again "
            "from video 1.\n   Add Input → Your Work → the notebook that ran the earlier GPU session (its output "
            "holds snapugc_confirm_preds.tar), then run again.\n   If no GPU session has run yet: re-import the "
            "notebook from GitHub and set FIRST_GPU_SESSION = True.")


def _excluded(spec: str) -> set[str]:
    """IDs never to sample: 'snapugc-used' (every video used in runs 1-4) or a file with one ID per line."""
    if not spec:
        return set()
    if spec == "snapugc-used":
        from .confirm import used_ids

        return used_ids()
    return {ln.strip() for ln in Path(spec).read_text().splitlines() if ln.strip() and not ln.startswith("#")}


def _confirm_snapugc(args) -> None:
    from .confirm import report, run_confirmation

    manifest = pd.read_csv(args.manifest, dtype={"video_id": str})
    res = run_confirmation(manifest, args.recognition_dir, args.audio_dir, n_boot=args.n_boot)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "confirmation_report.md").write_text(report(res))
    res["vs_metadata"].to_csv(out / "confirmation_vs_metadata.csv", index=False)
    res["sound_adds"].to_csv(out / "confirmation_sound_adds.csv", index=False)
    res["hook_directions"].to_csv(out / "confirmation_hook_directions.csv", index=False)
    res["predictions"].to_csv(out / "confirmation_predictions.csv", index=False)
    print(report(res))


def _confirm_snapugc_brain(args) -> None:
    import json

    from .confirm import brain_report, run_brain_confirmation

    unavailable: set[str] = set()
    for f in filter(None, args.unavailable.split(",")):
        if Path(f).exists():
            unavailable |= set(pd.read_csv(f, dtype={"video_id": str})["video_id"])
    sub = load_table(args.subcortical) if args.subcortical else None
    res = run_brain_confirmation(load_table(args.timeseries), unavailable=unavailable,
                                 subcortical_ts=sub, n_boot=args.n_boot)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    status = {k: res[k] for k in ("scored", "n_tier_a", "n_with_brain", "n_unavailable", "n_pending")}
    if res["scored"]:
        status["verdicts"] = res["verdicts"]
        (out / "tier_b_report.md").write_text(brain_report(res))
        res["alone"].to_csv(out / "tier_b_alone.csv", index=False)
        res["adds_to_metadata"].to_csv(out / "tier_b_adds_to_metadata.csv", index=False)
        res["vs_brain"].to_csv(out / "tier_b_clip_vs_brain.csv", index=False)
        res["predictions"].to_csv(out / "tier_b_predictions.csv", index=False)
        if res["subcortical"] is not None:
            res["subcortical"].to_csv(out / "tier_b_subcortical_exploratory.csv", index=False)
    else:
        status["reason"] = res["reason"]
    (out / "tier_b_status.json").write_text(json.dumps(status, indent=2))
    print(brain_report(res))


def _confirm_snapugc_nacc(args) -> None:
    import json

    from .confirm import nacc_report, run_nacc_confirmation

    res = run_nacc_confirmation(args.recognition_dir, args.bmd_emb, n_boot=args.n_boot)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if res["scored"]:
        (out / "tier_b4_report.md").write_text(nacc_report(res))
        res["predictions"].to_csv(out / "tier_b4_predictions.csv", index=False)
    (out / "tier_b4_status.json").write_text(json.dumps({k: v for k, v in res.items() if k != "predictions"}, indent=2))
    print(nacc_report(res))


def _snapugc_download(args) -> None:
    from .snapugc import done_ids, download_videos, load_labels, sample_candidates

    _refuse_restart(args)
    Path(args.videos_dir).mkdir(parents=True, exist_ok=True)
    labels = load_labels(args.labels, id_col=args.id_col or None)
    excluded = _excluded(getattr(args, "exclude_ids", ""))
    if excluded:
        before = len(labels)
        labels = labels[~labels["video_id"].isin(excluded)]
        print(f"Excluded {before - len(labels)} previously used videos")
    only = _only(getattr(args, "only_ids", ""))
    if only is not None:
        labels = labels[labels["video_id"].isin(only)]
        print(f"Restricted to {len(labels)} of {len(only)} listed videos")
    done = done_ids(args.done_dir) & set(labels["video_id"])
    need = max(args.n - len(done), 0)
    if done:
        print(f"{len(done)} videos already have predictions; downloading candidates for {need} more")
    if args.redownload_done and done:
        # videos processed in earlier runs: fetch the files again (e.g. for audio features)
        redo = labels[labels["video_id"].isin(done)]
        fb = None
        if args.mirror:
            from .snapugc import hf_mirror_index

            fb = hf_mirror_index(args.mirror, cache_path=Path(args.videos_dir).parent / f"{args.mirror}_index.json")
        rlog = download_videos(redo, args.videos_dir, workers=args.workers, fallback_urls=fb)
        print("Re-downloaded earlier videos:", rlog["status"].value_counts().to_dict())
    if need == 0:
        print("Nothing to download")
        return
    fallback = None
    if args.mirror:
        from .snapugc import hf_mirror_index

        fallback = hf_mirror_index(args.mirror, cache_path=Path(args.videos_dir).parent / f"{args.mirror}_index.json")
        in_mirror = labels["video_id"].isin(fallback)
        print(f"Mirror {args.mirror}: {len(fallback):,} videos indexed; covers {int(in_mirror.sum()):,} of "
              f"{len(labels):,} labelled videos. Dead official links fall back to it.")
        labels = labels[in_mirror | labels.get("url", pd.Series(index=labels.index)).notna()]
    candidates = sample_candidates(labels, int(need * args.oversample), seed=args.seed, exclude_ids=done,
                                   keep_without_url=bool(fallback))
    log = download_videos(candidates, args.videos_dir, workers=args.workers, fallback_urls=fallback)
    print(log["status"].value_counts().to_string())
    ok = log["status"].isin(["ok", "ok_mirror", "exists"]).sum()
    print(f"{ok}/{len(log)} videos available in {args.videos_dir}")


def _exploratory(spec: str) -> set[str] | None:
    if not spec:
        return None
    if spec == "snapugc-run1":
        from .pipeline import run1_exploratory_ids

        return run1_exploratory_ids()
    lines = Path(spec).read_text().splitlines()
    return {ln.strip() for ln in lines if ln.strip() and not ln.startswith("#")}


def _raw(preds_dir: str, manifest: pd.DataFrame):
    if not preds_dir:
        return None
    from .tribe_runner import raw_feature_table

    table = raw_feature_table(preds_dir, ids=set(manifest["video_id"].astype(str)))
    print(f"Raw features found for {len(table)} videos")
    return table


def _audio(audio_dir: str, manifest: pd.DataFrame):
    if not audio_dir:
        return None
    from .audio import audio_feature_table

    table = audio_feature_table(audio_dir, ids=set(manifest["video_id"].astype(str)))
    print(f"Audio features found for {len(table)} videos")
    return table


def _subcortical(source: str, manifest: pd.DataFrame):
    """Subcortical region time series (``--subcortical-from``: a preds/ folder or a saved table), or None."""
    if not source:
        return None
    from .tribe_runner import subcortical_from_preds

    ids = set(manifest["video_id"])
    if Path(source).is_dir():
        table = subcortical_from_preds(source, ids=ids)
    else:
        table = load_table(source)
        table = table[table["video_id"].astype(str).isin(ids)]
    print(f"Subcortical predictions: {table['video_id'].nunique()} of {len(manifest)} videos")
    return table if len(table) else None


def _vertex(source: str, manifest: pd.DataFrame, hook_seconds: float):
    """Vertex summaries (``--vertex-from``: a vertex-features file or a preds/ folder), or None."""
    if not source:
        return None
    from .vertex import load_vertex_features, vertex_summaries

    ids = set(manifest["video_id"])
    if Path(source).is_dir():
        feats = vertex_summaries(source, ids=ids, hook_seconds=hook_seconds)
        feats["hook_seconds"] = hook_seconds
    else:
        feats = load_vertex_features(source, ids=ids)
    print(f"Vertex summaries: {len(feats['video_id'])} of {len(manifest)} videos, "
          f"{feats['mean'].shape[1]:,} vertices" + (", with area labels" if "labels" in feats else ""))
    return feats if len(feats["video_id"]) else None


def _recognition(rec_dir: str, manifest: pd.DataFrame):
    if not rec_dir:
        return None
    from .recognition import recognition_feature_table

    table = recognition_feature_table(rec_dir, ids=set(manifest["video_id"].astype(str)))
    print(f"Recognition features found for {len(table)} videos")
    return table


def _recognition_extract(args) -> None:
    from .recognition import Recognizer, extract_recognition_features

    manifest = pd.read_csv(args.manifest, dtype={"video_id": str})
    log = extract_recognition_features(manifest, args.out, Recognizer(args.model, device=args.device),
                                       overwrite=args.overwrite, workers=args.workers or None)
    print(log["status"].value_counts().to_string())


def _embed_clips(args) -> None:
    from .recognition import Recognizer, embed_clips

    table = embed_clips(args.videos, Recognizer(args.model, device=args.device), args.out,
                        hook_seconds=args.seconds, workers=args.workers or None)
    print(f"Wrote {args.out}: {len(table)} clips, {table['n_frames'].mean():.1f} frames each on average")


def _smp_prepare(args) -> None:
    from .smpvideo import build_manifest, load_split
    from .snapugc import done_ids

    table = load_split(args.split)
    manifest = build_manifest(table, args.videos_dir, n=args.n or None, seed=args.seed,
                              include_ids=done_ids(args.done_dir) if args.done_dir else None)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(args.out, index=False)
    print(f"SMP-Video {args.split}: {len(table)} labelled videos from {table['uid'].nunique()} creators; "
          f"manifest of {len(manifest)} -> {args.out}")


def _smp_fetch(args) -> None:
    from .smpvideo import fetch_openings

    manifest = pd.read_csv(args.manifest, dtype={"video_id": str, "uid": str})
    if args.limit:
        manifest = manifest.head(args.limit)
    log = fetch_openings(manifest, seconds=args.seconds, workers=args.workers)
    log.to_csv(Path(args.manifest).with_name("fetch_log.csv"), index=False)
    print(log["status"].value_counts().to_string())


def _sources(spec: str):
    if not spec:
        return None
    from .snapugc import download_sources

    logs = [pd.read_csv(p, dtype={"video_id": str}) for p in spec.split(",") if Path(p).exists()]
    table = download_sources(*logs)
    print(f"Download source known for {len(table)} videos: {table['source'].value_counts().to_dict()}")
    return table


def _precision(preds_dir: str, manifest: pd.DataFrame):
    if not preds_dir:
        return None
    from .tribe_runner import prediction_info

    return prediction_info(preds_dir, ids=set(manifest["video_id"].astype(str)))


def _audio_extract(args) -> None:
    from .audio import AudioTagger, extract_audio_features

    manifest = pd.read_csv(args.manifest, dtype={"video_id": str})
    tagger = None if args.no_tagger else AudioTagger(device=args.device)
    log = extract_audio_features(manifest, args.out, tagger=tagger, overwrite=args.overwrite)
    print(log["status"].value_counts().to_string())


def _train_scores(args) -> None:
    from .pipeline import run_score_training

    manifest = pd.read_csv(args.manifest, dtype={"video_id": str})
    ts = load_table(args.timeseries)
    baseline = args.baseline_cols.split(",") if args.baseline_cols else None
    run_score_training(
        manifest, ts, args.targets.split(","), args.out,
        baseline_cols=baseline,
        group_col=args.group_col or None,
        normalize_within_group=args.normalize_within_group,
        hook_seconds=args.hook_seconds,
        n_splits=args.folds, seed=args.seed, title=args.title, n_boot=args.n_boot,
        exploratory_ids=_exploratory(args.exploratory_ids),
        raw_features=_raw(args.raw_from, manifest),
        audio_features=_audio(args.audio_from, manifest),
        recognition_features=_recognition(args.recognition_from, manifest),
        subcortical_ts=_subcortical(args.subcortical_from, manifest),
        vertex_features=_vertex(args.vertex_from, manifest, args.hook_seconds),
        sources=_sources(args.sources),
        precision_info=_precision(args.raw_from, manifest),
        n_perm=args.n_perm, cv_repeats=args.cv_repeats,
    )
    print(f"Wrote {args.out}/report.md")


def _extract(args) -> None:
    from .tribe_runner import TribeExtractor

    manifest = pd.read_csv(args.manifest, dtype={"video_id": str})
    table = "network_timeseries"
    if args.num_shards > 1:
        if not 0 <= args.shard_index < args.num_shards:
            raise SystemExit("--shard-index must be in [0, --num-shards)")
        manifest = manifest.iloc[args.shard_index :: args.num_shards]
        table = f"network_timeseries_shard{args.shard_index:03d}"
    if args.limit:
        manifest = manifest.head(args.limit)
    cache = Path(args.cache) if args.cache else Path(args.out) / "cache"
    deadline = time.time() + args.max_hours * 3600 if args.max_hours else None
    TribeExtractor(cache_folder=cache, device=args.device, precision=args.precision,
                   subcortical=args.subcortical or None).run(
        manifest, args.out, overwrite=args.overwrite, table_name=table, deadline=deadline
    )
    print(f"Wrote {table} to {args.out}")


def _timeseries_from_preds(args) -> None:
    from .tribe_runner import save_table, timeseries_from_preds

    ids = set(pd.read_csv(args.manifest, dtype={"video_id": str})["video_id"]) if args.manifest else None
    long = timeseries_from_preds(Path(args.out) / "preds", ids=ids)
    path = save_table(long, Path(args.out) / "network_timeseries")
    print(f"Wrote {path} ({long['video_id'].nunique()} videos)")


def _vertex_features(args) -> None:
    from .vertex import save_vertex_features, vertex_summaries

    ids = set(pd.read_csv(args.manifest, dtype={"video_id": str})["video_id"]) if args.manifest else None
    feats = vertex_summaries(args.preds, ids=ids, hook_seconds=args.hook_seconds)
    n, width = feats["mean"].shape
    if not n:
        raise SystemExit(f"No readable predictions under {args.preds}")
    labels = None
    if not args.no_areas:
        try:
            from .rois import load_hcp_vertex_labels

            labels = load_hcp_vertex_labels("fsaverage5")
            if len(labels) != width:
                print(f"Area labels cover {len(labels)} vertices, predictions have {width}: areas left out")
                labels = None
        except Exception as exc:  # no tribev2 / atlas download failed: the vertex analysis still runs
            print(f"Area labels unavailable ({type(exc).__name__}: {exc}); continuing with vertices only")
    path = save_vertex_features(args.out, feats, labels=labels, hook_seconds=args.hook_seconds)
    print(f"Wrote {path}: {n} videos x {width:,} vertices (mean and first {args.hook_seconds:g} s)"
          + ("" if labels is None else f", {len({a for a in labels if a})} areas labelled")
          + f", {path.stat().st_size / 1e6:.0f} MB")


def _subcortical_from_preds(args) -> None:
    from .tribe_runner import save_table, subcortical_from_preds

    ids = set(pd.read_csv(args.manifest, dtype={"video_id": str})["video_id"]) if args.manifest else None
    preds = Path(args.out) / "preds"
    table = subcortical_from_preds(preds, ids=ids)
    total = sum(1 for p in preds.glob("*.npz") if ids is None or p.stem in ids)
    n = table["video_id"].nunique()
    if not n:
        print(f"No subcortical predictions among {total} videos "
              "(extract with --subcortical; videos predicted earlier have cortex only)")
        return
    path = save_table(table, Path(args.out) / "subcortical_timeseries")
    print(f"Wrote {path}: {n} of {total} predicted videos include subcortex")


def _merge(args) -> None:
    from .tribe_runner import merge_shards

    print(f"Wrote {merge_shards(args.out)}")


def _train(args) -> None:
    from .pipeline import run_training

    manifest = pd.read_csv(args.manifest, dtype={"video_id": str})
    ts = load_table(args.timeseries)
    curves = pd.read_csv(args.retention, dtype={"video_id": str})
    if "duration_s" in manifest:
        durations = manifest.set_index("video_id")["duration_s"]
    else:
        durations = ts.groupby("video_id")["t"].max() + 1
    per_second = resample_to_seconds(curves, durations)
    baseline = args.baseline_cols.split(",") if args.baseline_cols else None
    run_training(manifest, ts, per_second, args.out, baseline_cols=baseline,
                 n_splits=args.folds, seed=args.seed)
    print(f"Wrote {args.out}/report.md")


def _score(args) -> None:
    models = joblib.load(args.models)
    ts = load_table(args.timeseries)
    vf = video_features(ts)
    manifest = pd.read_csv(args.manifest, dtype={"video_id": str}) if args.manifest else vf[["video_id"]]
    video = manifest.merge(vf.drop(columns=["duration_s"]) if "duration_s" in manifest else vf,
                           on="video_id")
    m = models["avg_retention"]
    video["pred_avg_retention_vs_creator_z"] = m["model"].predict(video[m["cols"]].to_numpy(float))
    sf = second_features(ts)
    d = models["dropoff"]
    sf["pred_dropoff_hazard"] = d["model"].predict(sf[d["cols"]].to_numpy(float))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    video[["video_id", "pred_avg_retention_vs_creator_z"]].sort_values(
        "pred_avg_retention_vs_creator_z", ascending=False
    ).to_csv(out / "video_scores.csv", index=False)
    sf[["video_id", "t", "pred_dropoff_hazard"]].to_csv(out / "dropoff_risk.csv", index=False)
    print(f"Wrote {out}/video_scores.csv and {out}/dropoff_risk.csv")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="neuroengage", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("demo", help="Run the full pipeline on synthetic data")
    d.add_argument("--out", default="results/demo")
    d.add_argument("--seed", type=int, default=0)
    d.add_argument("--null", action="store_true", help="Synthetic data with no brain signal")
    d.add_argument("--snapugc", action="store_true", help="Per-video scores (NAWP/ECR) instead of curves")
    d.set_defaults(func=_demo)

    sp = sub.add_parser("snapugc-prepare", help="Build a manifest from SnapUGC labels + videos")
    sp.add_argument("--labels", required=True, help="SnapUGC label CSV (train or val)")
    sp.add_argument("--videos-dir", required=True, help="Folder containing <Id>.mp4 files")
    sp.add_argument("--n", type=int, default=None, help="Stratified subsample size")
    sp.add_argument("--seed", type=int, default=0)
    sp.add_argument("--id-col", default="", help="Override the video id column name")
    sp.add_argument("--nawp-col", default="", help="Override the NAWP column name")
    sp.add_argument("--ecr-col", default="", help="Override the ECR column name")
    sp.add_argument("--out", default="work/snapugc_manifest.csv")
    sp.add_argument("--done-dir", default="", help="preds/ folder of earlier runs: always include them")
    sp.add_argument("--exclude-ids", default="", help="'snapugc-used' or a file of IDs never to include")
    sp.add_argument("--only-ids", default="", help="'snapugc-confirm' or a file of IDs: use only these videos")
    sp.add_argument("--first-session", action="store_true",
                    help="with --only-ids snapugc-confirm: allow a start with no earlier predictions")
    sp.set_defaults(func=_snapugc_prepare)

    sd = sub.add_parser("snapugc-download", help="Download a stratified sample of SnapUGC videos")
    sd.add_argument("--labels", required=True, help="SnapUGC label CSV with a Download_link column")
    sd.add_argument("--videos-dir", required=True)
    sd.add_argument("--n", type=int, required=True, help="Videos you want in the final run")
    sd.add_argument("--oversample", type=float, default=1.3, help="Extra candidates for dead links")
    sd.add_argument("--workers", type=int, default=8)
    sd.add_argument("--seed", type=int, default=0)
    sd.add_argument("--id-col", default="")
    sd.add_argument("--done-dir", default="", help="preds/ folder of earlier runs: skip those videos")
    sd.add_argument("--exclude-ids", default="", help="'snapugc-used' or a file of IDs never to sample")
    sd.add_argument("--only-ids", default="", help="'snapugc-confirm' or a file of IDs: download only these videos")
    sd.add_argument("--first-session", action="store_true",
                    help="with --only-ids snapugc-confirm: allow a start with no earlier predictions")
    sd.add_argument("--redownload-done", action="store_true",
                    help="Also fetch video files for videos processed in earlier runs (for audio features)")
    sd.add_argument("--mirror", default="", choices=["", "tcm03"],
                    help="Fall back to an unofficial Hugging Face copy of the SnapUGC videos for dead links")
    sd.set_defaults(func=_snapugc_download)

    ts_ = sub.add_parser("train-scores", help="Evaluate brain features vs baselines on per-video scores")
    ts_.add_argument("--manifest", required=True, help="CSV with video_id, targets, baseline cols")
    ts_.add_argument("--timeseries", default="work/network_timeseries")
    ts_.add_argument("--targets", default="nawp,ecr",
                     help="Comma-separated target columns (missing ones are skipped)")
    ts_.add_argument("--baseline-cols", default="duration_s", help="Comma-separated columns")
    ts_.add_argument("--group-col", default="", help="e.g. creator_id; empty = shuffled K-fold")
    ts_.add_argument("--normalize-within-group", action="store_true")
    ts_.add_argument("--hook-seconds", type=float, default=5.0,
                     help="Length of the opening window (SnapUGC's ECR uses 5 s)")
    ts_.add_argument("--folds", type=int, default=5)
    ts_.add_argument("--seed", type=int, default=0)
    ts_.add_argument("--title", default="Results")
    ts_.add_argument("--n-boot", type=int, default=2000, help="Bootstrap resamples for 95%% CIs")
    ts_.add_argument("--recognition-from", default="",
                     help="Folder from recognition-extract: exploratory scene-label/on-screen-text/title section")
    ts_.add_argument("--n-perm", type=int, default=200,
                     help="Shuffles for the sensitivity permutation test (0 = skip sensitivity checks)")
    ts_.add_argument("--cv-repeats", type=int, default=10, help="Extra fold seeds for the sensitivity check")
    ts_.add_argument("--sources", default="",
                     help="Comma-separated SnapUGC download logs (oldest first): official vs mirror checks")
    ts_.add_argument("--audio-from", default="",
                     help="audio features folder (from audio-extract): adds the audio comparison")
    ts_.add_argument("--raw-from", default="",
                     help="preds/ folder: add the raw-feature baseline (TRIBE's own inputs)")
    ts_.add_argument("--subcortical-from", default="",
                     help="preds/ folder or subcortical_timeseries table: add the subcortical comparison "
                          "(videos extracted with --subcortical)")
    ts_.add_argument("--vertex-from", default="",
                     help="vertex-features file (or a preds/ folder): add the vertex-level comparison, "
                          "every cortical vertex vs the network summary")
    ts_.add_argument("--exploratory-ids", default="",
                     help="'snapugc-run1' or a file of IDs used to choose the analysis; "
                          "adds a confirmatory test on the other videos")
    ts_.add_argument("--out", default="results/scores_run")
    ts_.set_defaults(func=_train_scores)

    e = sub.add_parser("extract", help="Run TRIBE v2 over videos (needs GPU + tribev2)")
    e.add_argument("--manifest", required=True, help="CSV with video_id,path")
    e.add_argument("--out", default="work")
    e.add_argument("--device", default="auto")
    e.add_argument("--overwrite", action="store_true")
    e.add_argument("--cache", default="", help="Feature cache dir (default <out>/cache)")
    e.add_argument("--limit", type=int, default=0, help="Only the first N videos (pilot runs)")
    e.add_argument("--shard-index", type=int, default=0)
    e.add_argument("--num-shards", type=int, default=1,
                   help="Split the manifest across machines; merge with merge-shards")
    e.add_argument("--precision", choices=["fp32", "fp16"], default="fp32",
                   help="fp16 is much faster on T4-class GPUs; check agreement with fp32 first")
    e.add_argument("--max-hours", type=float, default=0,
                   help="Stop starting new videos after this many hours (0 = no limit)")
    e.add_argument("--subcortical", nargs="?", const=SUBCORTICAL_CHECKPOINT, default="",
                   help="Also predict subcortical voxels with Meta's subcortical checkpoint "
                        f"(default repo: {SUBCORTICAL_CHECKPOINT}; CC BY-NC 4.0). Adds about a second per video")
    e.set_defaults(func=_extract)

    au = sub.add_parser("audio-extract", help="Audio descriptors + AudioSet tags/embeddings (AST) per video")
    au.add_argument("--manifest", required=True, help="CSV with video_id,path")
    au.add_argument("--out", required=True, help="Folder for <video_id>.npz audio features")
    au.add_argument("--no-tagger", action="store_true", help="Descriptors only (no AST model)")
    au.add_argument("--device", default="auto")
    au.add_argument("--overwrite", action="store_true")
    au.set_defaults(func=_audio_extract)

    tp = sub.add_parser("timeseries-from-preds",
                        help="Rebuild network_timeseries from <out>/preds/*.npz (e.g. after a crashed shard)")
    tp.add_argument("--out", default="work")
    tp.add_argument("--manifest", default="", help="Only these video_ids (default: all)")
    tp.set_defaults(func=_timeseries_from_preds)

    vf = sub.add_parser("vertex-features",
                        help="Per-vertex summaries (whole-video mean, opening mean) of saved cortical predictions")
    vf.add_argument("--preds", required=True, help="Folder of <video_id>.npz predictions")
    vf.add_argument("--out", required=True, help="Output .npz")
    vf.add_argument("--manifest", default="", help="Only these video_ids (default: all)")
    vf.add_argument("--hook-seconds", type=float, default=5.0)
    vf.add_argument("--no-areas", action="store_true", help="Skip the HCP-MMP1 area labels (needs tribev2)")
    vf.set_defaults(func=_vertex_features)

    sc = sub.add_parser("subcortical-from-preds",
                        help="Region time series (accumbens, caudate, ...) from <out>/preds/*.npz "
                             "extracted with --subcortical")
    sc.add_argument("--out", default="work")
    sc.add_argument("--manifest", default="", help="Only these video_ids (default: all)")
    sc.set_defaults(func=_subcortical_from_preds)

    rc = sub.add_parser("recognition-extract",
                        help="CLIP scene labels/embeddings + on-screen text (OCR) + title meaning per video")
    rc.add_argument("--manifest", required=True, help="CSV with video_id,path[,title]")
    rc.add_argument("--out", required=True, help="Folder for <video_id>.npz recognition features")
    rc.add_argument("--model", default="openai/clip-vit-base-patch16")
    rc.add_argument("--device", default="auto")
    rc.add_argument("--workers", type=int, default=0, help="Threads for decoding + OCR (default: all CPUs)")
    rc.add_argument("--overwrite", action="store_true")
    rc.set_defaults(func=_recognition_extract)

    ec = sub.add_parser("embed-clips",
                        help="CLIP image embeddings of every video in a folder (e.g. BOLD Moments clips), as one .npz")
    ec.add_argument("--videos", required=True, help="Folder searched recursively for .mp4/.webm/.mov/...")
    ec.add_argument("--out", required=True, help="Output .npz (ids, paths, hook embeddings)")
    ec.add_argument("--seconds", type=int, default=5, help="Embed the first N seconds (1 frame per second)")
    ec.add_argument("--model", default="openai/clip-vit-base-patch16")
    ec.add_argument("--device", default="auto")
    ec.add_argument("--workers", type=int, default=0)
    ec.set_defaults(func=_embed_clips)

    sp_ = sub.add_parser("smp-prepare", help="SMP-Video manifest: labels, creator stats, metadata baseline")
    sp_.add_argument("--split", default="train", choices=["train", "test"])
    sp_.add_argument("--videos-dir", required=True, help="Where the video openings will be written")
    sp_.add_argument("--out", required=True)
    sp_.add_argument("--n", type=int, default=0, help="Total videos (0 = all); stratified across popularity")
    sp_.add_argument("--seed", type=int, default=0)
    sp_.add_argument("--done-dir", default="", help="preds/ folder of earlier runs: always include them")
    sp_.set_defaults(func=_smp_prepare)

    cf = sub.add_parser("confirm-snapugc", help="Locked confirmation (Tier A): frozen models on never-used videos")
    cf.add_argument("--manifest", required=True, help="CSV with video_id, path, ecr, title_n_words, has_description")
    cf.add_argument("--recognition-dir", required=True)
    cf.add_argument("--audio-dir", required=True)
    cf.add_argument("--n-boot", type=int, default=2000)
    cf.add_argument("--out", required=True)
    cf.set_defaults(func=_confirm_snapugc)

    cb = sub.add_parser("confirm-snapugc-brain",
                        help="Locked confirmation (Tier B, claims B1-B3): the frozen brain model on the Tier A videos, "
                             "scored only once TRIBE has been tried on all of them")
    cb.add_argument("--timeseries", required=True, help="TRIBE network time series of the confirmation videos")
    cb.add_argument("--unavailable", default="",
                    help="Comma-separated CSVs (column video_id): videos that could not be downloaded or failed in TRIBE")
    cb.add_argument("--subcortical", default="", help="subcortical_timeseries table (exploratory section)")
    cb.add_argument("--n-boot", type=int, default=2000)
    cb.add_argument("--out", required=True)
    cb.set_defaults(func=_confirm_snapugc_brain)

    cn = sub.add_parser("confirm-snapugc-nacc",
                        help="Locked confirmation, claim B4: the real-fMRI reward readout on the Tier A videos (no GPU)")
    cn.add_argument("--recognition-dir", required=True, help="Tier A recognition features")
    cn.add_argument("--bmd-emb", required=True, help="bmd_clip_embeddings.npz (embed-clips on the BOLD Moments clips)")
    cn.add_argument("--n-boot", type=int, default=2000)
    cn.add_argument("--out", required=True)
    cn.set_defaults(func=_confirm_snapugc_nacc)

    sf = sub.add_parser("smp-fetch", help="Download SMP-Video files and keep only their opening seconds")
    sf.add_argument("--manifest", required=True)
    sf.add_argument("--seconds", type=float, default=10.0)
    sf.add_argument("--workers", type=int, default=8)
    sf.add_argument("--limit", type=int, default=0)
    sf.set_defaults(func=_smp_fetch)

    mg = sub.add_parser("merge-shards", help="Combine sharded extract outputs")
    mg.add_argument("--out", default="work")
    mg.set_defaults(func=_merge)

    t = sub.add_parser("train", help="Evaluate brain features vs baselines and fit models")
    t.add_argument("--manifest", required=True, help="CSV with video_id,creator_id[,duration_s,...]")
    t.add_argument("--timeseries", default="work/network_timeseries")
    t.add_argument("--retention", required=True, help="CSV with video_id,t,retention")
    t.add_argument("--baseline-cols", default="", help="Comma-separated manifest columns")
    t.add_argument("--folds", type=int, default=5)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--out", default="results/run")
    t.set_defaults(func=_train)

    s = sub.add_parser("score", help="Score new videos with trained models")
    s.add_argument("--models", required=True)
    s.add_argument("--timeseries", required=True)
    s.add_argument("--manifest", default="", help="Needed if baseline cols came from it")
    s.add_argument("--out", default="results/scores")
    s.set_defaults(func=_score)

    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args.func(args)


if __name__ == "__main__":
    main()
