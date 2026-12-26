"""Vertex-level summaries of TRIBE's cortical predictions.

The main analysis compresses each prediction (20,484 cortical vertices per second)
to 14 networks x 7 summaries = 98 numbers. To check whether that compression,
and not TRIBE itself, is what loses predictive information, these helpers keep
every vertex: its whole-video mean and its mean over the opening seconds, with the
same definitions as :func:`neuroengage.features.video_features`.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

STATS = ("mean", "hook")
PREFIX = "vtx:"
AREA_PREFIX = "area:"


def vertex_summaries(preds_dir: str | Path, ids: set[str] | None = None, hook_seconds: float = 5.0,
                     progress_every: int = 200) -> dict[str, np.ndarray]:
    """``{"video_id": (n,), "mean": (n, V), "hook": (n, V)}`` from ``preds/*.npz``.

    Unreadable or empty predictions are skipped, as are files whose vertex count
    differs from the first one read.
    """
    from .tribe_runner import try_load

    paths = [p for p in sorted(Path(preds_dir).glob("*.npz")) if ids is None or p.stem in ids]
    vids, means, hooks = [], [], []
    n_vertices = None
    for i, path in enumerate(paths, 1):
        pred = try_load(path, with_preds=True)
        if pred is None or pred.preds.ndim != 2 or not len(pred.preds) or not pred.preds.shape[1]:
            continue
        if n_vertices is None:
            n_vertices = pred.preds.shape[1]
        if pred.preds.shape[1] != n_vertices:
            logger.warning("%s has %d vertices, expected %d: skipped", path.name, pred.preds.shape[1], n_vertices)
            continue
        order = np.argsort(pred.times, kind="stable")
        t, y = np.asarray(pred.times, float)[order], np.asarray(pred.preds, np.float32)[order]
        if not np.isfinite(y).all():
            logger.warning("%s has non-finite predictions: skipped", path.name)
            continue
        hook = t < t[0] + hook_seconds
        vids.append(path.stem)
        means.append(y.mean(axis=0))
        hooks.append(y[hook].mean(axis=0))
        if progress_every and i % progress_every == 0:
            print(f"  vertex summaries: {i}/{len(paths)} files", flush=True)
    width = n_vertices or 0
    return {"video_id": np.array(vids, dtype=str),
            "mean": np.stack(means).astype(np.float32) if means else np.zeros((0, width), np.float32),
            "hook": np.stack(hooks).astype(np.float32) if hooks else np.zeros((0, width), np.float32)}


def save_vertex_features(path: str | Path, feats: dict[str, np.ndarray], labels=None,
                         hook_seconds: float = 5.0) -> Path:
    """Write the summaries (and, if given, one area name per vertex) to one ``.npz``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    extra = {} if labels is None else {"labels": np.asarray(labels, dtype=str)}
    np.savez(path, video_id=np.asarray(feats["video_id"], dtype=str), mean=feats["mean"], hook=feats["hook"],
             hook_seconds=np.float32(hook_seconds), **extra)
    return path


def load_vertex_features(path: str | Path, ids: set[str] | None = None) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as d:
        out = {k: d[k] for k in ("video_id", "mean", "hook")}
        if "labels" in d.files:
            out["labels"] = d["labels"]
        if "hook_seconds" in d.files:
            out["hook_seconds"] = float(d["hook_seconds"])
    out["video_id"] = out["video_id"].astype(str)
    if ids is not None:
        keep = np.isin(out["video_id"], list(ids))
        out.update(video_id=out["video_id"][keep], mean=out["mean"][keep], hook=out["hook"][keep])
    return out


def vertex_frame(feats: dict[str, np.ndarray]) -> pd.DataFrame:
    """One row per video: ``vtx:<stat>:<vertex>`` and, with labels, ``area:<stat>:<name>`` (area means)."""
    blocks = [feats[s] for s in STATS]
    names = [f"{PREFIX}{s}:{j}" for s in STATS for j in range(feats[s].shape[1])]
    labels = feats.get("labels")
    if labels is not None and len(labels) == feats["mean"].shape[1]:
        labels = np.asarray(labels, dtype=str)
        areas = [a for a in sorted(set(labels.tolist())) if a]
        member = np.stack([labels == a for a in areas]).astype(np.float32)
        member /= member.sum(axis=1, keepdims=True)
        for s in STATS:
            blocks.append(feats[s] @ member.T)
            names += [f"{AREA_PREFIX}{s}:{a}" for a in areas]
    frame = pd.DataFrame(np.hstack(blocks).astype(np.float32), columns=names)
    frame.insert(0, "video_id", np.asarray(feats["video_id"], dtype=str))
    return frame
