"""Region label for each output of TRIBE v2's subcortical checkpoint.

`facebook/tribev2-subcortical` predicts 8,808 voxels: the Harvard-Oxford
subcortical atlas (maxprob, 50% threshold, 2 mm) without cortex, white matter
and brain stem, in the order `data[mask > 0]` gives (neuralset 0.0.2's
`MaskProjector(mask="subcortical")`). This script rebuilds that order from
TemplateFlow's copy of the atlas and writes one region code per output to
`src/neuroengage/data/tribe_subcortical_labels.npz`.

    python analysis/subcortical/make_labels.py

The voxel order was checked against the checkpoint itself: with this order,
neighbouring voxels' predictions correlate at 0.97 (0.74 with the left-right
flipped order, 0.45 for random pairs). See README.md in this folder.
"""

from __future__ import annotations

import urllib.request
from pathlib import Path

import nibabel as nib
import numpy as np

URL = ("https://templateflow.s3.amazonaws.com/tpl-MNI152NLin6Asym/"
       "tpl-MNI152NLin6Asym_res-02_atlas-HOSPA_desc-th50_dseg.nii.gz")
# Harvard-Oxford subcortical codes -> region (left and right pooled)
REGIONS = {
    "ventricles": (3, 14), "thalamus": (4, 15), "caudate": (5, 16), "putamen": (6, 17),
    "pallidum": (7, 18), "hippocampus": (9, 19), "amygdala": (10, 20), "accumbens": (11, 21),
}
EXCLUDED = (0, 1, 2, 8, 12, 13)  # background, white matter, cortex, brain stem
N_OUTPUTS = 8808
OUT = Path(__file__).resolve().parents[2] / "src/neuroengage/data/tribe_subcortical_labels.npz"


def main() -> None:
    path = Path(__file__).with_name("work") / "hospa_th50_2mm.nii.gz"
    path.parent.mkdir(exist_ok=True)
    if not path.exists():
        urllib.request.urlretrieve(URL, path)
    img = nib.load(path)
    if img.affine[0, 0] <= 0:
        raise SystemExit("Expected the atlas in RAS orientation (positive x step)")
    atlas = np.asarray(img.dataobj).astype(int)
    codes = atlas[~np.isin(atlas, EXCLUDED)]  # C order, as data[mask > 0]
    if codes.size != N_OUTPUTS:
        raise SystemExit(f"{codes.size} voxels, the checkpoint has {N_OUTPUTS} outputs")
    names = np.array(list(REGIONS))
    region = np.full(codes.size, -1, np.int8)
    for i, (name, pair) in enumerate(REGIONS.items()):
        region[np.isin(codes, pair)] = i
    assert (region >= 0).all()
    right = np.isin(codes, [p[1] for p in REGIONS.values()])
    np.savez_compressed(OUT, region=region, right=right, names=names)
    print(f"Wrote {OUT}:", {n: int((region == i).sum()) for i, n in enumerate(names)})


if __name__ == "__main__":
    main()
