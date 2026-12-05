"""How well does TRIBE v2 predict real cortical responses to 3-second clips?

Real: 10 people's responses to the 102 BOLD Moments test clips on fsaverage5
(05_fsaverage_test_responses.py), averaged over people. Predicted: TRIBE v2 run on the
same clips (notebooks/kaggle_bmd_tribe.ipynb), averaged over the clip's seconds.

Three measures, each against what the data allow:
* per-vertex accuracy: Pearson r across the 102 clips between predicted and real response,
  compared with the vertex's noise ceiling (sqrt of the split-half reliability of the
  10-person mean, 5 vs 5 people, Spearman-Brown);
* clip identification: each clip's predicted cortical pattern (after removing the
  average pattern) is matched against all 102 real patterns; top-1 accuracy (chance 1%)
  and median rank;
* when two TRIBE variants are given (e.g. with and without the clip's audio), which one
  matches better, vertex by vertex.

    python analysis/bold_moments/06_tribe_validation.py bmd_tribe_preds_asis.tar [bmd_tribe_preds_muted.tar]
"""

from __future__ import annotations

import io
import sys
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
REAL = HERE / "work" / "fsavg"


def load_real():
    subs = sorted(REAL.glob("sub-*.npz"))
    if not subs:
        raise FileNotFoundError(f"run 05_fsaverage_test_responses.py first ({REAL})")
    data = [np.load(s) for s in subs]
    vids = [str(v) for v in data[0]["videos"]]
    per = np.stack([np.hstack([d["left__mean"], d["right__mean"]]) for d in data])        # (subjects, 102, 20484)
    nc = np.mean([np.r_[d["left__noiseceiling"], d["right__noiseceiling"]] for d in data], axis=0)
    return vids, per, nc


def split_half_reliability(per: np.ndarray, n_splits: int = 50, seed: int = 0) -> np.ndarray:
    """Per-vertex reliability of the group mean across clips (Spearman-Brown corrected)."""
    rng = np.random.default_rng(seed)
    rs = []
    for _ in range(n_splits):
        p = rng.permutation(len(per))
        a, b = per[p[: len(per) // 2]].mean(0), per[p[len(per) // 2:]].mean(0)
        rs.append(colcorr(a, b))
    r = np.nanmean(rs, axis=0)
    return 2 * r / (1 + r)


def colcorr(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pearson r of each column of a with the same column of b (rows = clips)."""
    a = a - a.mean(0)
    b = b - b.mean(0)
    den = np.sqrt((a ** 2).sum(0) * (b ** 2).sum(0))
    with np.errstate(invalid="ignore", divide="ignore"):
        return (a * b).sum(0) / den


def load_tribe(tar_path: str, vids: list[str]) -> dict[str, np.ndarray]:
    """{clip id in `vids` form: predicted response averaged over the clip's seconds}."""
    preds = {}
    with tarfile.open(tar_path) as tar:
        for m in tar.getmembers():
            if m.isfile() and m.name.endswith(".npz"):
                with np.load(io.BytesIO(tar.extractfile(m).read())) as d:
                    p, t = d["preds"], d["times"]
                    dur = float(d["duration"]) if "duration" in d.files else np.inf
                    keep = t < dur - 1e-6
                    preds[Path(m.name).stem] = (p[keep] if keep.any() else p).mean(0)
    key = {k.lstrip("vid").lstrip("0") or "0": k for k in preds}
    out = {}
    for v in vids:
        k = key.get(v.lstrip("vid").lstrip("0") or "0")
        if k is not None:
            out[v] = preds[k]
    return out


def identification(pred: np.ndarray, real: np.ndarray, mask: np.ndarray) -> tuple[float, float]:
    p = pred[:, mask] - pred[:, mask].mean(0)
    r = real[:, mask] - real[:, mask].mean(0)
    p = (p - p.mean(1, keepdims=True)) / p.std(1, keepdims=True)
    r = (r - r.mean(1, keepdims=True)) / r.std(1, keepdims=True)
    sim = p @ r.T / p.shape[1]                         # (predicted clip, real clip)
    ranks = (sim > np.diag(sim)[:, None]).sum(1)        # 0 = correct clip is the best match
    return float(np.mean(ranks == 0)), float(np.median(ranks) + 1)


def main(tars: list[str]) -> None:
    vids, per, nc_dataset = load_real()
    real = per.mean(0)
    rel = split_half_reliability(per)
    ceiling = np.sqrt(np.clip(rel, 0, None))
    reliable = rel > 0.3
    print(f"{per.shape[0]} people, {real.shape[0]} clips, {real.shape[1]} vertices; "
          f"{reliable.sum()} vertices with group reliability > 0.3 (median ceiling there {np.median(ceiling[reliable]):.2f})")
    rows, acc = [], {}
    loaded = {Path(t).stem.replace("bmd_tribe_preds_", ""): load_tribe(t, vids) for t in tars}
    common = [v for v in vids if all(v in d for d in loaded.values())]
    missing = sorted(set(vids) - set(common))
    print(f"scoring the {len(common)} clips every variant has" + (f" (missing: {', '.join(missing)})" if missing else ""))
    keep = np.array([v in set(common) for v in vids])
    real = real[keep]
    for name, d in loaded.items():
        pred = np.stack([d[v] for v in common])
        r = colcorr(pred, real)
        acc[name] = r
        top1, med_rank = identification(pred, real, reliable)
        rows.append({"variant": name,
                     "median r, reliable vertices": np.nanmedian(r[reliable]),
                     "median r / ceiling, reliable": np.nanmedian((r / ceiling)[reliable]),
                     "share of reliable vertices with r > 0": np.mean(r[reliable] > 0),
                     "clip identification top-1 (chance 1%)": top1,
                     f"median rank of the right clip (of {len(common)})": med_rank})
    table = pd.DataFrame(rows)
    print(table.round(3).to_string(index=False))
    if len(acc) == 2:
        a, b = list(acc)
        d = acc[a] - acc[b]
        print(f"\n{a} vs {b}: {a} better at {np.mean(d[reliable] > 0):.0%} of reliable vertices "
              f"(median difference {np.nanmedian(d[reliable]):+.3f})")
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    table.to_csv(out / "tribe_validation.csv", index=False)
    np.savez_compressed(out / "tribe_validation_vertexwise.npz", reliability=rel.astype(np.float32),
                        **{f"r_{k}": v.astype(np.float32) for k, v in acc.items()})


if __name__ == "__main__":
    main(sys.argv[1:])
