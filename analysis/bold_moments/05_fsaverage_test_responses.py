"""Real cortical responses to the 102 BOLD Moments test clips, on TRIBE's surface (fsaverage5).

TRIBE v2 predicts 20,484 vertices of fsaverage5. fsaverage meshes are nested: the
first 10,242 vertices of each fsaverage hemisphere *are* fsaverage5, so the dataset's
full-resolution betas are subsampled without interpolation. For each subject this keeps
the responses averaged over the 10 viewings and over odd/even viewings (for
reliability), plus the dataset's noise ceiling. ~27 GB is streamed one file at a time;
outputs go to work/fsavg/ (not committed; regenerate with this script).

    python analysis/bold_moments/05_fsaverage_test_responses.py
"""

from __future__ import annotations

import json
import pickle
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
OUT = HERE / "work" / "fsavg"
N5 = 10242  # vertices per hemisphere in fsaverage5


def main(urls_json: str) -> None:
    urls = json.load(open(urls_json))
    OUT.mkdir(parents=True, exist_ok=True)
    subjects = sorted({k.split("_")[0] for k in urls})
    for sub in subjects:
        out = OUT / f"{sub}.npz"
        if out.exists():
            continue
        t0, res = time.time(), {}
        for hemi in ("left", "right"):
            tmp = OUT / "tmp.pkl"
            subprocess.run(["curl", "-s", "--retry", "3", "-o", str(tmp),
                            urls[f"{sub}_organized_betas_task-test_hemi-{hemi}_normalized.pkl"]], check=True)
            obj = pickle.load(open(tmp, "rb"))
            tmp.unlink()
            betas = next(a for a in obj if isinstance(a, np.ndarray) and a.ndim == 3)[:, :, :N5]  # (102, 10, 10242)
            vids = next(a for a in obj if isinstance(a, (list, tuple)) or (isinstance(a, np.ndarray) and a.ndim == 1))
            res[f"{hemi}__mean"] = betas.mean(axis=1).astype(np.float32)
            res[f"{hemi}__odd"] = betas[:, 0::2].mean(axis=1).astype(np.float32)
            res[f"{hemi}__even"] = betas[:, 1::2].mean(axis=1).astype(np.float32)
            res["videos"] = np.array(list(vids))
            nc_path = OUT / "nc.pkl"
            subprocess.run(["curl", "-s", "--retry", "3", "-o", str(nc_path),
                            urls[f"{sub}_noiseceiling_space-fsaverage_task-test_hemi-{hemi}_n-10.pkl"]], check=True)
            nc = pickle.load(open(nc_path, "rb"))
            nc_path.unlink()
            res[f"{hemi}__noiseceiling"] = np.asarray(nc[0])[:N5].astype(np.float32)
            del obj, betas
        np.savez_compressed(out, **res)
        print(sub, f"{time.time() - t0:.0f} s", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
