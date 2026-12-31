"""Group TRIBE v2's cortical predictions into functional networks.

TRIBE v2 predicts activity on the fsaverage5 mesh (10,242 vertices per
hemisphere, 20,484 total, left hemisphere first). Individual vertices are
noisy and not interpretable on their own, so we average them into a small
set of networks that the neuroforecasting literature links to attention,
valuation and aversion.

Networks are defined as unions of HCP-MMP1 (Glasser et al., 2016) areas, the
same parcellation TRIBE v2 ships helpers for (``tribev2.utils.get_hcp_labels``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

FSAVERAGE5_VERTICES_PER_HEMI = 10242
FSAVERAGE5_VERTICES = 2 * FSAVERAGE5_VERTICES_PER_HEMI


@dataclass(frozen=True)
class Network:
    name: str
    areas: tuple[str, ...]
    rationale: str


NETWORKS: tuple[Network, ...] = (
    Network(
        "visual_early",
        ("V1", "V2", "V3", "V4"),
        "Low-level visual drive: motion, contrast, cuts.",
    ),
    Network(
        "visual_motion",
        ("MT", "MST", "FST", "V4t", "LO1", "LO2", "LO3"),
        "Motion and object processing.",
    ),
    Network(
        "face_body",
        ("FFC", "PIT", "VVC", "PHA1", "TPOJ2", "TPOJ3"),
        "Faces, bodies and scenes: people on screen.",
    ),
    Network(
        "auditory",
        ("A1", "LBelt", "MBelt", "PBelt", "RI", "A4", "A5"),
        "Sound and music.",
    ),
    Network(
        "language",
        ("44", "45", "47l", "55b", "STSda", "STSdp", "STSva", "STSvp", "PSL", "TPOJ1"),
        "Speech comprehension and narrative.",
    ),
    Network(
        "dorsal_attention",
        ("FEF", "PEF", "LIP", "VIP", "MIP", "AIP", "IPS1", "IP0", "IP1", "7AL", "7PC"),
        "Goal-directed, sustained attention (where the eyes go).",
    ),
    Network(
        "ventral_attention",
        ("PGi", "PFm", "PF", "STV"),
        "Stimulus-driven reorienting: surprise and salient events.",
    ),
    Network(
        "salience_insula",
        ("AAIC", "AVI", "MI", "FOP4", "FOP5", "a24pr", "p32pr", "a32pr"),
        "Anterior insula/cingulate: arousal; anterior-insula activity forecasts "
        "aversion and skipping (Tong et al., 2020).",
    ),
    Network(
        "valuation_mpfc",
        ("10r", "10v", "10pp", "OFC", "pOFC", "11l", "13l", "s32", "25", "a24", "p32"),
        "Medial prefrontal / orbitofrontal valuation. Cortical stand-in for the "
        "ventral striatum, which TRIBE v2's released weights do not cover.",
    ),
    Network(
        "default_mode",
        ("7m", "31pv", "31pd", "v23ab", "d23ab", "PCV", "RSC", "POS1"),
        "Default-mode network: rises when attention drifts.",
    ),
)

NETWORK_NAMES: tuple[str, ...] = tuple(n.name for n in NETWORKS)


def build_network_masks(
    vertex_labels: np.ndarray | list[str],
    networks: tuple[Network, ...] = NETWORKS,
    strict: bool = False,
) -> dict[str, np.ndarray]:
    """Return ``{network_name: boolean vertex mask}``.

    Parameters
    ----------
    vertex_labels:
        One HCP-MMP1 area name per vertex (``""`` for unlabeled vertices),
        e.g. from :func:`load_hcp_vertex_labels`.
    strict:
        If True, raise when an area listed in a network is missing from
        ``vertex_labels``. Otherwise missing areas are ignored, but a network
        that ends up with no vertices still raises.
    """
    labels = np.asarray(vertex_labels, dtype=object)
    present = set(labels.tolist())
    masks: dict[str, np.ndarray] = {}
    for net in networks:
        missing = [a for a in net.areas if a not in present]
        if strict and missing:
            raise ValueError(f"{net.name}: areas not in vertex labels: {missing}")
        mask = np.isin(labels, net.areas)
        if not mask.any():
            raise ValueError(f"Network {net.name!r} matched no vertices")
        masks[net.name] = mask
    return masks


def network_timeseries(preds: np.ndarray, masks: dict[str, np.ndarray]) -> pd.DataFrame:
    """Average vertex predictions within each network.

    ``preds`` has shape ``(n_timesteps, n_vertices)``, as returned by
    ``TribeModel.predict``. Returns a ``(n_timesteps, n_networks + 2)`` frame
    with one column per network plus two whole-cortex signals:

    * ``global``: mean predicted activity across cortex.
    * ``pattern_shift``: 1 - correlation between consecutive cortical
      patterns. High values mark moments where the predicted brain state
      changes sharply (event boundaries, cuts, topic shifts), a cheap proxy
      for novelty-driven attention capture. The first timestep is 0.
    """
    preds = np.asarray(preds, dtype=np.float64)
    if preds.ndim != 2:
        raise ValueError(f"preds must be 2-D (time, vertices), got {preds.shape}")
    for name, mask in masks.items():
        if mask.shape[0] != preds.shape[1]:
            raise ValueError(
                f"mask {name!r} has {mask.shape[0]} vertices, preds have {preds.shape[1]}"
            )
    out = {name: preds[:, mask].mean(axis=1) for name, mask in masks.items()}
    out["global"] = preds.mean(axis=1)
    out["pattern_shift"] = _pattern_shift(preds)
    return pd.DataFrame(out)


def _pattern_shift(preds: np.ndarray) -> np.ndarray:
    shift = np.zeros(preds.shape[0])
    if preds.shape[0] < 2:
        return shift
    centered = preds - preds.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(centered, axis=1)
    norms[norms == 0] = 1.0
    unit = centered / norms[:, None]
    corr = np.einsum("ij,ij->i", unit[1:], unit[:-1])
    shift[1:] = 1.0 - corr
    return shift


# The two HCP-MMP1 annotation files MNE downloads for TRIBE v2's helper: the MD5 MNE pins, then where
# to get the file. MNE only knows the first address, which sometimes refuses automated downloads
# (HTTP 403); the second is the same file in the same host's storage.
HCP_ANNOT_FILES: dict[str, tuple[str, tuple[str, ...]]] = {
    "lh.HCPMMP1.annot": ("46a102b59b2fb1bb4bd62d51bf02e975", (
        "https://ndownloader.figshare.com/files/5528816",
        "https://s3-eu-west-1.amazonaws.com/pfigshare-u-files/5528816/lh.HCPMMP1.annot")),
    "rh.HCPMMP1.annot": ("75e96b331940227bbcb07c1c791c2463", (
        "https://ndownloader.figshare.com/files/5528819",
        "https://s3-eu-west-1.amazonaws.com/pfigshare-u-files/5528819/rh.HCPMMP1.annot")),
}
HCP_ANNOT_SEARCH = ("/kaggle/input",)   # copies saved by an earlier run (plus $NEUROENGAGE_ATLAS_DIR)


def ensure_hcp_annot(label_dir, files: dict | None = None, search: tuple[str, ...] | None = None,
                     timeout: float = 60.0) -> list[str]:
    """Put the HCP-MMP1 annotation files into ``label_dir`` if they are missing.

    Sources, in order: a copy under ``search`` or ``$NEUROENGAGE_ATLAS_DIR``, then each download
    address. A copy is accepted only if its MD5 is the one MNE pins, so every source gives the
    identical atlas. Returns where each file came from; raises if a file could not be obtained.
    """
    import hashlib
    import os
    import urllib.request
    from pathlib import Path

    files = HCP_ANNOT_FILES if files is None else files
    roots = [r for r in (os.environ.get("NEUROENGAGE_ATLAS_DIR"), *(HCP_ANNOT_SEARCH if search is None else search)) if r]
    label_dir = Path(label_dir)
    label_dir.mkdir(parents=True, exist_ok=True)
    origins = []
    for name, (md5, urls) in files.items():
        dest = label_dir / name
        if dest.exists() and hashlib.md5(dest.read_bytes()).hexdigest() == md5:
            origins.append(f"{name}: already there")
            continue
        local = [p.as_uri() for r in roots if Path(r).is_dir() for p in sorted(Path(r).rglob(name))]
        errors = []
        for src in (*local, *urls):
            try:
                req = urllib.request.Request(src, headers={"User-Agent": "Mozilla/5.0 (neuroengage atlas fetch)"})
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    data = resp.read()
                if hashlib.md5(data).hexdigest() != md5:
                    raise ValueError("checksum mismatch")
                tmp = dest.with_name(dest.name + ".part")
                tmp.write_bytes(data)
                tmp.replace(dest)
                origins.append(f"{name}: {src}")
                break
            except Exception as exc:
                errors.append(f"{src}: {type(exc).__name__}: {exc}")
        else:
            raise RuntimeError(f"Could not get {name}. Tried: " + " | ".join(errors))
    return origins


_FSAVERAGE_VERTICES_PER_HEMI = {"fsaverage3": 642, "fsaverage4": 2562, "fsaverage5": 10242,
                                "fsaverage6": 40962, "fsaverage": 163842}


def hcp_labels_from_annot(label_dir, mesh: str = "fsaverage5") -> np.ndarray:
    """Per-vertex area names read straight from the two annotation files in ``label_dir``.

    Gives what TRIBE v2's ``get_hcp_vertex_labels`` gives (same names, same vertex order) without
    MNE's 1.6 GB sample dataset: fsaverage meshes are nested, so the first vertices of the full
    mesh are the coarser mesh. Needs ``nibabel``.
    """
    from pathlib import Path

    import nibabel.freesurfer as fs

    n = _FSAVERAGE_VERTICES_PER_HEMI[mesh]
    out = []
    for hemi in ("lh", "rh"):
        idx, _, names = fs.read_annot(str(Path(label_dir) / f"{hemi}.HCPMMP1.annot"))
        if (idx < 0).any():
            raise ValueError(f"{hemi}.HCPMMP1.annot has vertices without an area")
        names = [(x.decode() if isinstance(x, bytes) else str(x))[2:].replace("_ROI", "") for x in names]
        out += [names[i] for i in idx[:n]]
    return np.asarray(out, dtype=object)


def load_hcp_vertex_labels(mesh: str = "fsaverage5") -> np.ndarray:
    """Per-vertex HCP-MMP1 area names for ``mesh`` (left then right hemisphere).

    First choice: TRIBE v2's own helper (needs ``tribev2`` with ``mne``), after the annotation
    files have been fetched by :func:`ensure_hcp_annot`, which knows a second download address.
    If that fails (it also downloads MNE's sample dataset from another host), the files are read
    directly with :func:`hcp_labels_from_annot`, which gives the same labels.
    """
    from pathlib import Path

    try:  # pragma: no cover - needs tribev2, mne and its sample data
        import mne
        from tribev2.utils import get_hcp_vertex_labels

        label_dir = Path(mne.datasets.sample.data_path()) / "subjects" / "fsaverage" / "label"
        try:
            for origin in ensure_hcp_annot(label_dir):
                print("Brain atlas file", origin, flush=True)
        except Exception as exc:
            print(f"Brain atlas: backup sources failed ({exc}); trying MNE's own download", flush=True)
        return np.asarray(get_hcp_vertex_labels(mesh=mesh, combine=False), dtype=object)
    except Exception as exc:
        print(f"Brain atlas: TRIBE's helper failed ({type(exc).__name__}: {str(exc)[:200]}); "
              "reading the atlas files directly", flush=True)
    own = Path.home() / ".cache" / "neuroengage" / "atlas"
    for origin in ensure_hcp_annot(own):
        print("Brain atlas file", origin, flush=True)
    return hcp_labels_from_annot(own, mesh)


# --- Subcortex (TRIBE v2's subcortical checkpoint) ---------------------------

SUBCORTICAL_REGIONS: tuple[str, ...] = (
    "thalamus", "caudate", "putamen", "pallidum", "hippocampus", "amygdala", "accumbens",
)
# The checkpoint's mask also covers the lateral ventricles (fluid, no grey matter).
# Their prediction is kept as a negative control: it should carry no signal of its own.
SUBCORTICAL_CONTROL = "ventricles"
SUBCORTICAL_PREFIX = "sub_"
SUBCORTICAL_COLUMNS: tuple[str, ...] = tuple(
    f"{SUBCORTICAL_PREFIX}{r}" for r in (*SUBCORTICAL_REGIONS, SUBCORTICAL_CONTROL)
)


def load_subcortical_masks() -> dict[str, np.ndarray]:
    """``{region: boolean mask}`` over the outputs of ``facebook/tribev2-subcortical``.

    Regions are Harvard-Oxford subcortical structures, left and right pooled.
    The label file is built by ``analysis/subcortical/make_labels.py``.
    """
    from importlib import resources

    with resources.files("neuroengage").joinpath("data/tribe_subcortical_labels.npz").open("rb") as fh:
        with np.load(fh, allow_pickle=False) as data:
            region, names = data["region"], [str(n) for n in data["names"]]
    return {name: region == i for i, name in enumerate(names)}


def subcortical_timeseries(sub_preds: np.ndarray, masks: dict[str, np.ndarray] | None = None) -> pd.DataFrame:
    """Average predicted subcortical voxels within each region.

    ``sub_preds`` is ``(n_timesteps, n_voxels)`` from the subcortical
    checkpoint. Returns one ``sub_<region>`` column per region.
    """
    masks = masks or load_subcortical_masks()
    sub_preds = np.asarray(sub_preds, dtype=np.float64)
    n_vox = len(next(iter(masks.values())))
    if sub_preds.ndim != 2 or sub_preds.shape[1] != n_vox:
        raise ValueError(f"sub_preds must be (time, {n_vox}), got {sub_preds.shape}")
    return pd.DataFrame({f"{SUBCORTICAL_PREFIX}{name}": sub_preds[:, masks[name]].mean(axis=1)
                         for name in (*SUBCORTICAL_REGIONS, SUBCORTICAL_CONTROL)})
