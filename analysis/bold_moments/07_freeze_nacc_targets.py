"""Package the inputs of the NAcc image readout that confirmation claim B4 rebuilds.

Writes ``src/neuroengage/data/bmd_nacc_targets.npz``: the group-mean nucleus accumbens response
to each BOLD Moments clip (the regression target in ``03_image_readout_to_snapugc.py``, same
computation) and the file-name-to-clip mapping from the dataset's annotations. With these and
the clips' CLIP embeddings (``neuroengage embed-clips``, kept private), ``neuroengage.confirm.
fit_nacc_readout`` refits the readout with the same recipe and checks that it reproduces the
held-out correlation recorded in ``results/image_readout.csv``.

    python analysis/bold_moments/07_freeze_nacc_targets.py
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
spec = importlib.util.spec_from_file_location("readout", HERE / "03_image_readout_to_snapugc.py")
readout = importlib.util.module_from_spec(spec)
spec.loader.exec_module(readout)


def main() -> None:
    data = np.load(HERE / "data" / "bmd_roi_responses.npz")
    ann = readout.load_annotations()
    stems = sorted(Path(v["MiT_filename"]).stem for v in ann.values())
    by_mit = {Path(v["MiT_filename"]).stem: k for k, v in ann.items()}
    out = HERE.parents[1] / "src" / "neuroengage" / "data" / "bmd_nacc_targets.npz"
    np.savez_compressed(
        out,
        train_keys=np.array([v[3:] for v in data["train__videos"]]),
        train_nacc=readout.group_mean(data, "train", "nacc"),
        test_keys=np.array([v[3:] for v in data["test__videos"]]),
        test_nacc=readout.group_mean(data, "test", "nacc"),
        mit_stems=np.array(stems), mit_keys=np.array([by_mit[s] for s in stems]),
    )
    with np.load(out) as d:
        print(out, {k: (d[k].shape, str(d[k].dtype)) for k in d.files}, f"{out.stat().st_size / 1e3:.0f} KB")


if __name__ == "__main__":
    main()
