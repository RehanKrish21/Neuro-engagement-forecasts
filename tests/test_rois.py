import numpy as np
import pandas as pd
import pytest

from neuroengage.rois import (
    FSAVERAGE5_VERTICES,
    NETWORK_NAMES,
    NETWORKS,
    build_network_masks,
    network_timeseries,
)
from neuroengage.synthetic import make_vertex_predictions


@pytest.fixture
def vertex_labels():
    """Fake fsaverage5 labelling: each network's areas get a block of vertices."""
    labels = np.full(FSAVERAGE5_VERTICES, "", dtype=object)
    areas = sorted({a for n in NETWORKS for a in n.areas})
    rng = np.random.default_rng(0)
    idx = rng.permutation(FSAVERAGE5_VERTICES)[: len(areas) * 50]
    for i, area in enumerate(areas):
        labels[idx[i * 50 : (i + 1) * 50]] = area
    return labels


def test_networks_have_unique_names_and_disjoint_areas():
    assert len(set(NETWORK_NAMES)) == len(NETWORK_NAMES)
    seen = {}
    for net in NETWORKS:
        for area in net.areas:
            assert area not in seen, f"{area} in {seen.get(area)} and {net.name}"
            seen[area] = net.name


def test_masks_cover_expected_vertices(vertex_labels):
    masks = build_network_masks(vertex_labels, strict=True)
    assert set(masks) == set(NETWORK_NAMES)
    for net in NETWORKS:
        assert masks[net.name].sum() == 50 * len(net.areas)


def test_missing_network_raises():
    with pytest.raises(ValueError, match="matched no vertices"):
        build_network_masks(np.array(["V1", "V2"], dtype=object))


def test_network_timeseries_recovers_planted_signal(vertex_labels):
    rng = np.random.default_rng(1)
    planted = pd.DataFrame({n: rng.normal(size=30) for n in NETWORK_NAMES})
    preds = make_vertex_predictions(vertex_labels, planted, noise=0.3)
    ts = network_timeseries(preds, build_network_masks(vertex_labels))
    assert ts.shape == (30, len(NETWORK_NAMES) + 2)
    for name in NETWORK_NAMES:
        assert np.corrcoef(ts[name], planted[name])[0, 1] > 0.95


def test_pattern_shift_detects_state_change():
    preds = np.zeros((6, 100))
    rng = np.random.default_rng(2)
    a, b = rng.normal(size=100), rng.normal(size=100)
    preds[:3] = a
    preds[3:] = b
    shift = network_timeseries(preds, {"all": np.ones(100, bool)})["pattern_shift"]
    assert shift[0] == 0
    assert shift[3] > 0.5
    assert np.allclose(shift[[1, 2, 4, 5]], 0, atol=1e-9)


def test_shape_mismatch_raises():
    with pytest.raises(ValueError, match="vertices"):
        network_timeseries(np.zeros((4, 10)), {"x": np.ones(11, bool)})


def test_atlas_files_come_from_a_backup_source_and_are_checksum_checked(tmp_path, monkeypatch):
    import hashlib

    import pytest

    from neuroengage.rois import HCP_ANNOT_FILES, ensure_hcp_annot

    good, bad = b"real atlas bytes", b"something else"
    md5 = hashlib.md5(good).hexdigest()
    (tmp_path / "web").mkdir()
    (tmp_path / "web" / "good.bin").write_bytes(good)
    (tmp_path / "web" / "bad.bin").write_bytes(bad)
    refused = (tmp_path / "web" / "missing.bin").as_uri()   # stands in for the address that answers 403
    files = {"lh.X.annot": (md5, (refused, (tmp_path / "web" / "bad.bin").as_uri(), (tmp_path / "web" / "good.bin").as_uri()))}
    monkeypatch.delenv("NEUROENGAGE_ATLAS_DIR", raising=False)

    # first address refused, second gives the wrong file, third is accepted
    origins = ensure_hcp_annot(tmp_path / "label", files=files, search=())
    assert (tmp_path / "label" / "lh.X.annot").read_bytes() == good and origins[0].endswith("good.bin")
    assert ensure_hcp_annot(tmp_path / "label", files=files, search=()) == ["lh.X.annot: already there"]

    # a copy saved by an earlier run is used before any download; a corrupt one on disk is replaced
    saved = tmp_path / "input" / "earlier_run" / "atlas"
    saved.mkdir(parents=True)
    (saved / "lh.X.annot").write_bytes(good)
    (tmp_path / "label2").mkdir()
    (tmp_path / "label2" / "lh.X.annot").write_bytes(bad)
    origins = ensure_hcp_annot(tmp_path / "label2", files={"lh.X.annot": (md5, (refused,))}, search=(str(tmp_path / "input"),))
    assert "earlier_run" in origins[0] and (tmp_path / "label2" / "lh.X.annot").read_bytes() == good

    # nothing usable: a clear error and no file left behind
    with pytest.raises(RuntimeError, match="Could not get lh.X.annot"):
        ensure_hcp_annot(tmp_path / "label3", files={"lh.X.annot": (md5, (refused, (tmp_path / "web" / "bad.bin").as_uri()))}, search=())
    assert not list((tmp_path / "label3").iterdir())

    # the shipped table: MNE's two files, each with a second address
    assert set(HCP_ANNOT_FILES) == {"lh.HCPMMP1.annot", "rh.HCPMMP1.annot"}
    assert all(len(md5) == 32 and len(urls) >= 2 for md5, urls in HCP_ANNOT_FILES.values())


def test_labels_read_straight_from_annot_files(tmp_path, monkeypatch):
    import pytest

    fs = pytest.importorskip("nibabel.freesurfer")
    import neuroengage.rois as rois

    n = 30
    ctab = np.array([[25, 5, 25, 0], [220, 20, 10, 0], [20, 30, 140, 0]])
    for hemi, side in (("lh", "L"), ("rh", "R")):
        idx = np.arange(n) % 3
        fs.write_annot(str(tmp_path / f"{hemi}.HCPMMP1.annot"), idx, ctab, ["???", f"{side}_V1_ROI", f"{side}_10pp_ROI"],
                       fill_ctab=True)
    monkeypatch.setitem(rois._FSAVERAGE_VERTICES_PER_HEMI, "tiny", 12)
    labels = rois.hcp_labels_from_annot(tmp_path, "tiny")
    # left then right, only the first 12 vertices of each, names as TRIBE's helper writes them
    assert len(labels) == 24 and list(labels[:3]) == ["?", "V1", "10pp"] and list(labels[12:15]) == ["?", "V1", "10pp"]
