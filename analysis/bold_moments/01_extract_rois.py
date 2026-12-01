"""Real fMRI responses to 1,102 three-second clips, averaged within reward/salience regions.

Source: the BOLD Moments Dataset (Lahner et al., 2024, Nature Communications; OpenNeuro
ds005165, CC0): 10 people, 1,000 training clips seen 3 times and 102 test clips seen
10 times each. Uses the recommended ``derivatives/versionB/MNI152`` betas (GLMsingle,
z-scored per voxel).

Regions (Harvard-Oxford atlas, TemplateFlow tpl-MNI152NLin6Asym, 25% threshold):
nucleus accumbens (reward), anterior insula (insula anterior to y = 5 mm), frontal
medial cortex (ventromedial PFC, valuation), amygdala, and intracalcarine cortex
(primary visual cortex, a positive control). The atlas template (MNI152NLin6Asym)
differs slightly from fMRIPrep's MNI152NLin2009cAsym; at 2.5 mm voxels the
mismatch is about a voxel.

Downloads ~35 GB in total, one subject at a time, keeping only region averages
(``data/bmd_roi_responses.npz``, ~1 MB, already in the repo). Needs ``nibabel``.

    python analysis/bold_moments/01_extract_rois.py
"""

from __future__ import annotations

import json
import pickle
import subprocess
import time
import urllib.request
from pathlib import Path

import nibabel as nib
import numpy as np

HERE = Path(__file__).parent
WORK = HERE / "work"
DATASET, TAG = "ds005165", "1.0.4"
TEMPLATEFLOW = "https://s3.amazonaws.com/templateflow/tpl-MNI152NLin6Asym/"
ATLASES = {
    "sub": "tpl-MNI152NLin6Asym_res-02_atlas-HOSPA_desc-th25_dseg.nii.gz",   # subcortical
    "cor": "tpl-MNI152NLin6Asym_res-02_atlas-HOCPA_desc-th25_dseg.nii.gz",   # cortical
}


def ls(tree: str | None = None) -> list[dict]:
    """Files in an OpenNeuro snapshot directory (``tree`` = directory id)."""
    sub = f'(tree: "{tree}")' if tree else ""
    q = '{ snapshot(datasetId: "%s", tag: "%s") { files%s { id filename size directory urls } } }' % (DATASET, TAG, sub)
    req = urllib.request.Request("https://openneuro.org/crn/graphql", json.dumps({"query": q}).encode(),
                                 {"content-type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=60))["data"]["snapshot"]["files"]


def child(tree: str | None, name: str) -> dict:
    return next(f for f in ls(tree) if f["filename"] == name)


def load_atlas(name: str):
    path = WORK / name
    if not path.exists():
        urllib.request.urlretrieve(TEMPLATEFLOW + name, path)
    img = nib.load(path)
    return np.asarray(img.dataobj).astype(int), img.affine


def lookup(labels, affine, xyz):
    """Nearest-neighbour atlas label at world (MNI) coordinates."""
    ijk = np.rint(nib.affines.apply_affine(np.linalg.inv(affine), xyz)).astype(int)
    ok = np.all((ijk >= 0) & (ijk < labels.shape), axis=1)
    out = np.zeros(len(xyz), int)
    out[ok] = labels[tuple(ijk[ok].T)]
    return out


def region_masks(mask_img, sub_atlas, cor_atlas) -> dict[str, np.ndarray]:
    ijk = np.argwhere(mask_img.get_fdata() > 0)          # C order = order of the betas' voxel axis
    xyz = nib.affines.apply_affine(mask_img.affine, ijk)
    s, c = lookup(*sub_atlas, xyz), lookup(*cor_atlas, xyz)
    return {
        "nacc": np.isin(s, [11, 21]), "nacc_l": s == 11, "nacc_r": s == 21,
        "ains": (c == 2) & (xyz[:, 1] > 5),
        "mpfc": c == 25,
        "amygdala": np.isin(s, [10, 20]),
        "v1": c == 24,
    }


def main() -> None:
    WORK.mkdir(exist_ok=True)
    sub_atlas, cor_atlas = load_atlas(ATLASES["sub"]), load_atlas(ATLASES["cor"])
    glm = child(child(child(child(None, "derivatives")["id"], "versionB")["id"], "MNI152")["id"], "GLM")["id"]
    subjects = sorted(f["filename"] for f in ls(glm) if f["filename"].startswith("sub-"))
    out: dict[str, np.ndarray] = {}
    for sub in subjects:
        files = {f["filename"]: f["urls"][0] for f in ls(child(child(glm, sub)["id"], "prepared_betas")["id"])}
        for task in ("train", "test"):
            t0, tmp = time.time(), WORK / "betas.pkl"
            subprocess.run(["curl", "-s", "--retry", "3", "-o", str(tmp),
                            files[f"{sub}_organized_betas_task-{task}_normalized.pkl"]], check=True)
            betas, videos, mask_img = pickle.load(open(tmp, "rb"))     # (videos, reps, voxels), ids, mask
            tmp.unlink()
            for region, m in region_masks(mask_img, sub_atlas, cor_atlas).items():
                out[f"{sub}__{task}__{region}"] = betas[:, :, m].mean(axis=2).astype(np.float32)
                out[f"{sub}__nvox__{region}"] = np.int32(m.sum())
            out[f"{task}__videos"] = np.array(videos)
            print(sub, task, f"{time.time() - t0:.0f} s", flush=True)
    (HERE / "data").mkdir(exist_ok=True)
    np.savez_compressed(HERE / "data" / "bmd_roi_responses.npz", **out)


if __name__ == "__main__":
    main()
