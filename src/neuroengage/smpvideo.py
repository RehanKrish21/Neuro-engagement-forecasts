"""SMP-Video (SMP Challenge 2025 video track): TikTok posts with a popularity score.

Hugging Face dataset ``smpchallenge/SMP-Video`` (gated; accept the SMP Challenge
Community License first). The train split has 4,000 labelled videos from 3,488
creators; the label ``popularity`` is a log-scale engagement score. Unlike
SnapUGC it comes with the creator's statistics (followers, total likes, number of
videos), so the baseline is much stronger: does a video's *opening* predict its
popularity beyond who posted it?

Videos are fetched one by one from the Hub and cut to their opening (default
10 s, the part a hook model sees), and the full file is deleted, so a run never
needs the whole 26 GB on disk.
"""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from .snapugc import _stratified

logger = logging.getLogger(__name__)

REPO = "smpchallenge/SMP-Video"
OPENING_SECONDS = 10
# Primary baseline. The creator's total likes ("likes"/"heart" count) is NOT in it: that count
# includes this video's own likes, so for creators with few videos it partly *is* the outcome
# (target leakage). Followers stay as audience size, but a viral video can bring followers too,
# so CREATOR_FREE_COLS gives a stricter baseline without any creator statistics.
BASELINE_COLS = [
    "log_followers", "log_user_videos", "log_following",
    "duration_s", "n_hashtags", "caption_chars", "original_sound", "post_hour", "post_weekday",
    "video_height", "is_english",
]
CREATOR_FREE_COLS = [c for c in BASELINE_COLS if c not in ("log_followers", "log_user_videos", "log_following")]
LEAKY_COLS = ["log_user_likes"]
ORIGINAL_PREREG_COLS = ["log_followers", "log_user_likes", *BASELINE_COLS[1:]]   # as registered on 2026-12-02


def _read_jsonl(path: str | Path) -> pd.DataFrame:
    with open(path, encoding="utf-8") as fh:
        return pd.DataFrame([json.loads(line) for line in fh if line.strip()])


def hub_file(name: str, token: str | None = None) -> str:
    from huggingface_hub import hf_hub_download

    return hf_hub_download(REPO, name, repo_type="dataset", token=token)


def features_from_tables(meta: pd.DataFrame, users: pd.DataFrame, posts: pd.DataFrame | None = None,
                         split: str = "train") -> pd.DataFrame:
    """One row per video: ``video_id``, ``uid``, ``popularity``, ``hf_file`` and baseline columns."""
    df = meta.copy()
    users = users.drop_duplicates("uid")
    df = df.merge(users, on="uid", how="left")
    if posts is not None and "post_text_language" in posts:
        df = df.merge(posts[["pid", "post_text_language", "post_location"]].drop_duplicates("pid"), on="pid", how="left")
    caption = df.get("post_content", pd.Series("", index=df.index)).fillna("").astype(str)
    time = pd.to_datetime(df.get("post_time"), errors="coerce")
    music = df.get("music_title", pd.Series("", index=df.index)).fillna("").astype(str).str.lower()
    out = pd.DataFrame({
        "video_id": df["vid"].astype(str),
        "uid": df["uid"].astype(str),
        "pid": df["pid"].astype(str),
        "hf_file": [f"video_file/{split}/{f}" for f in df["file_name"]],
        "popularity": pd.to_numeric(df.get("popularity"), errors="coerce"),
        "log_followers": np.log1p(pd.to_numeric(df.get("user_follower_count"), errors="coerce")),
        "log_user_likes": np.log1p(pd.to_numeric(df.get("user_likes_count"), errors="coerce")),
        "log_user_videos": np.log1p(pd.to_numeric(df.get("user_video_count"), errors="coerce")),
        "log_following": np.log1p(pd.to_numeric(df.get("user_following_count"), errors="coerce")),
        "duration_s": pd.to_numeric(df.get("video_duration"), errors="coerce"),
        "n_hashtags": caption.map(lambda s: len([t for t in s.split(",") if t.strip()])),
        "caption_chars": caption.str.len(),
        "original_sound": music.str.startswith("original sound").astype(float),
        "post_hour": time.dt.hour.astype(float),
        "post_weekday": time.dt.weekday.astype(float),
        "video_height": pd.to_numeric(df.get("video_height"), errors="coerce"),
        "is_english": (df.get("post_text_language", pd.Series("", index=df.index)) == "en").astype(float),
    })
    # creator stats can be missing; fill with the median so models still run (flagged)
    out["user_stats_missing"] = out["log_followers"].isna().astype(float)
    for c in BASELINE_COLS + LEAKY_COLS:
        out[c] = out[c].fillna(out[c].median())
    return out


def load_split(split: str = "train", token: str | None = None) -> pd.DataFrame:
    """Download the (small) metadata tables of a split and build :func:`features_from_tables`."""
    meta = _read_jsonl(hub_file(f"video_file/{split}/metadata.jsonl", token))
    users = _read_jsonl(hub_file(f"{split}/SMP-Video_anonymized_users_{split}.jsonl", token))
    posts = _read_jsonl(hub_file(f"{split}/SMP-Video_anonymized_posts_{split}.jsonl", token))
    return features_from_tables(meta, users, posts, split)


def build_manifest(table: pd.DataFrame, videos_dir: str | Path, n: int | None = None, seed: int = 0,
                   include_ids: set[str] | None = None) -> pd.DataFrame:
    """Videos to process: everything in ``include_ids`` (already done), then a sample
    stratified across the popularity range up to ``n``. ``path`` = where the opening goes."""
    table = table[table["popularity"].notna()].copy()
    include_ids = set(include_ids or ())
    keep = table["video_id"].isin(include_ids)
    rest = table[~keep]
    if n is not None:
        rest = _stratified(rest, max(n - int(keep.sum()), 0), seed, "popularity", 10)
    manifest = pd.concat([table[keep], rest]).reset_index(drop=True)
    manifest["path"] = [str(Path(videos_dir) / f"{v}.mp4") for v in manifest["video_id"]]
    return manifest


def cut_opening(src: str | Path, dest: str | Path, seconds: float = OPENING_SECONDS) -> bool:
    """Keep the first ``seconds`` (stream copy, no re-encoding). False if ffmpeg fails."""
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(src), "-t", str(seconds),
           "-c", "copy", "-movflags", "+faststart", str(dest)]
    try:
        ok = subprocess.run(cmd, capture_output=True, timeout=300).returncode == 0
    except subprocess.TimeoutExpired:
        ok = False
    return ok and Path(dest).exists() and Path(dest).stat().st_size > 0


def fetch_openings(
    manifest: pd.DataFrame,
    seconds: float = OPENING_SECONDS,
    workers: int = 8,
    token: str | None = None,
    download: Callable[[str], str] | None = None,
) -> pd.DataFrame:
    """Download each video, write its opening to ``manifest.path``, delete the full file.

    Resumable (existing openings are kept). ``download`` maps a Hub file name to a
    local path (default: ``hf_hub_download`` into a temporary cache that is removed
    file by file). Returns ``video_id, status``.
    """
    tmp_root = Path(manifest["path"].iloc[0]).parent / ".full"
    tmp_root.mkdir(parents=True, exist_ok=True)
    if download is None:
        from huggingface_hub import hf_hub_download

        def download(name: str) -> str:
            return hf_hub_download(REPO, name, repo_type="dataset", token=token, local_dir=str(tmp_root))

    def one(row) -> dict:
        dest = Path(row.path)
        if dest.exists() and dest.stat().st_size > 0:
            return {"video_id": row.video_id, "status": "exists"}
        try:
            full = Path(download(row.hf_file))
        except Exception as exc:  # gated / network
            return {"video_id": row.video_id, "status": f"download_error: {type(exc).__name__}"}
        ok = cut_opening(full, dest, seconds)
        full.unlink(missing_ok=True)
        return {"video_id": row.video_id, "status": "ok" if ok else "cut_error"}

    rows = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, res in enumerate(pool.map(one, manifest.itertuples(index=False)), 1):
            rows.append(res)
            if i % 200 == 0 or i == len(manifest):
                ok = sum(r["status"] in ("ok", "exists") for r in rows)
                logger.info("SMP-Video openings %d/%d (%d ok)", i, len(manifest), ok)
    shutil.rmtree(tmp_root, ignore_errors=True)
    return pd.DataFrame(rows)
