"""Pack a run's many small files into a few archives (and unpack them next run).

Kaggle fails to attach a notebook's output as an input when the output holds
thousands of small files (it shows a red mark without a message). Runs therefore
work on temporary disk and save only a handful of ``.tar`` archives, which the
next run unpacks to carry over brain predictions and features. Members are stored
uncompressed: ``.npz`` files are already compressed.
"""

from __future__ import annotations

import glob
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd


def pack(src_dir: str | Path, tar_path: str | Path, pattern: str = "*.npz") -> int:
    """Write every file matching ``pattern`` in ``src_dir`` into ``tar_path`` (flat). Returns the count."""
    files = sorted(Path(src_dir).glob(pattern))
    tmp = Path(str(tar_path) + ".part")
    with tarfile.open(tmp, "w") as tar:
        for f in files:
            tar.add(f, arcname=f.name)
    tmp.replace(tar_path)
    return len(files)


def unpack(search_glob: str, dest_dir: str | Path) -> int:
    """Extract members of every archive matching ``search_glob`` into ``dest_dir``.

    Existing files are kept, so the newest run's own files win. Only plain files
    with a simple name are extracted (no paths, links or devices). Returns the
    number of files added.
    """
    dest = Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)
    added = 0
    for path in sorted(glob.glob(search_glob, recursive=True)):
        with tarfile.open(path, "r") as tar:
            for m in tar.getmembers():
                name = Path(m.name).name
                if not m.isfile() or name != m.name or name.startswith("."):
                    continue
                out = dest / name
                if out.exists():
                    continue
                src = tar.extractfile(m)
                if src is not None:
                    out.write_bytes(src.read())
                    added += 1
    return added


def content_scalars(manifest: pd.DataFrame, feature_dirs: list[str | Path],
                    keep: list[str] | None = None) -> pd.DataFrame:
    """One row per manifest video: chosen manifest columns + every scalar (non-embedding)
    feature from the ``.npz`` files in ``feature_dirs`` (recognition, audio). Small enough
    to download and analyse anywhere."""
    rows: dict[str, dict[str, float]] = {}
    for d in feature_dirs:
        for f in Path(d).glob("*.npz"):
            try:
                with np.load(f) as z:
                    for k in z.files:
                        if not k.startswith("emb"):
                            rows.setdefault(f.stem, {})[k.split("__", 1)[-1]] = float(z[k])
            except Exception:  # unreadable file: skip
                continue
    feats = pd.DataFrame.from_dict(rows, orient="index").rename_axis("video_id").reset_index()
    cols = [c for c in (keep or list(manifest.columns)) if c in manifest]
    base = manifest[cols].copy()
    base["video_id"] = base["video_id"].astype(str)
    return base.merge(feats, on="video_id", how="left") if len(feats) else base
