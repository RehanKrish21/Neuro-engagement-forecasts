import numpy as np
import pandas as pd

from neuroengage.pipeline import run_score_training
from neuroengage.sensitivity import (
    _folds, flexible_baseline, primary_gain, residual_permutation_test, run_sensitivity,
)
from neuroengage.snapugc import download_sources
from neuroengage.synthetic import make_score_dataset


def _data(seed, brain_signal=0.0, duration_effect=False, n=300):
    rng = np.random.default_rng(seed)
    d = rng.uniform(5, 60, n)
    y = 0.3 * rng.normal(size=n) + rng.normal(size=n)          # weakly predictable baseline part
    df = pd.DataFrame({"video_id": [str(i) for i in range(n)], "duration_s": d,
                       "meta": y * 0.3 + rng.normal(size=n)})
    if duration_effect:                                       # target depends on duration non-linearly
        y = y + 1.5 * np.cos(d / 8)
    brain = rng.normal(size=(n, 20))
    brain[:, 0] += brain_signal * y
    if duration_effect:                                       # brain encodes the same non-linear duration
        brain[:, 1] += 2 * np.cos(d / 8)
    for j in range(20):
        df[f"net{j}__mean"] = brain[:, j]
    df["y"] = y
    return df, ["duration_s", "meta"], [f"net{j}__mean" for j in range(20)]


def _perm_p(df, base_cols, brain_cols, n_perm=60):
    y = df["y"].to_numpy()
    folds = _folds(df, 5, 0, None)
    return residual_permutation_test(y, df[base_cols].to_numpy(), df[brain_cols].to_numpy(),
                                     flexible_baseline(df, base_cols), folds, np.ones(len(y), bool),
                                     n_perm=n_perm)


def test_permutation_test_detects_signal_not_noise():
    assert _perm_p(*_data(0, brain_signal=0.6))["p_value"] < 0.05
    assert _perm_p(*_data(1, brain_signal=0.0))["p_value"] > 0.05


def test_duration_encoded_by_brain_is_not_counted_as_brain_signal():
    df, base_cols, brain_cols = _data(2, duration_effect=True)
    res = run_sensitivity(df, "y", "y", base_cols, brain_cols, None, n_perm=60, cv_repeats=2, n_boot=100)
    r = res.set_index("check")
    # the linear baseline misses the non-linear duration effect, the brain features "find" it ...
    assert r.loc["permutation test: primary gain", "value"] > 0.05
    # ... but the duration-aware checks don't credit the brain features for it
    assert r.loc["permutation test: primary gain", "p_value"] > 0.05
    assert r.loc["flexible-duration baseline: gain of avg(baseline_flex,brain)", "value"] < 0.03


def test_sensitivity_matches_primary_and_checks_sources(tmp_path):
    manifest, ts = make_score_dataset(seed=4, n_creators=10, videos_per_creator=12)
    explo = set(manifest["video_id"].astype(str)[:40])
    sources = pd.DataFrame({"video_id": manifest["video_id"].astype(str),
                            "source": np.where(np.arange(len(manifest)) % 2, "mirror", "official")})
    res = run_score_training(manifest, ts, ["ecr"], tmp_path, hook_seconds=5, n_boot=50, exploratory_ids=explo,
                             sources=sources, n_perm=10, cv_repeats=2)
    sens = pd.read_csv(tmp_path / "sensitivity.csv").set_index("check")
    pooled = res["pooled"]
    primary = pooled[pooled["subset"].str.startswith("confirmatory")
                     & (pooled["feature_set"] == "avg(baseline,brain)")]["gain_vs_baseline"].iloc[0]
    assert abs(sens.loc["permutation test: primary gain", "value"] - primary) < 1e-9   # same quantity
    assert sens.loc["permutation test: primary gain", "n"] == len(manifest) - 40
    assert {"primary gain within official files", "brain features predict source (AUC)"} <= set(sens.index)
    assert "Sensitivity checks" in (tmp_path / "report.md").read_text()
    assert res["info"]["source_counts"] == {"mirror": 60, "official": 60}


def test_download_sources_keep_first_success():
    old = pd.DataFrame({"video_id": ["1", "2", "3"], "status": ["ok", "http_403|mirror_http_404", "ok_mirror"]})
    new = pd.DataFrame({"video_id": [1, 2, 3], "status": ["ok_mirror", "ok", "ok"]})
    src = download_sources(old, new).set_index("video_id")["source"].to_dict()
    assert src == {"1": "official", "3": "mirror", "2": "official"}


def test_primary_gain_definition():
    y = np.arange(10.0)
    assert primary_gain(y, y, y, np.ones(10, bool)) == 0.0
