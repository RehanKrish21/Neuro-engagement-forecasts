import numpy as np
import pandas as pd

from neuroengage.cli import main
from neuroengage.pipeline import run_score_training
from neuroengage.synthetic import make_score_dataset
from neuroengage.tribe_runner import (
    TribeExtractor, TribePrediction, raw_feature_table, summarize_raw,
)


class Seg:
    def __init__(self, start, duration):
        self.start, self.duration = start, duration


def test_summarize_raw_trims_padding_and_hook_window():
    t = np.arange(20, dtype=np.float32)                         # 20 samples over a 10 s window (2 Hz)
    video = np.broadcast_to(t, (1, 2, 3, 20)).copy()             # B, L, H, T: value = sample index
    audio = np.broadcast_to(t, (1, 4, 20)).copy()                # no layer axis
    out = summarize_raw([({"video": video, "audio": audio}, [Seg(100.0, 10.0)])], t0=100.0, duration=6.0)
    assert out["video__mean"].shape == (6,) and out["audio__mean"].shape == (4,)
    assert np.allclose(out["video__mean"], np.arange(12).mean())  # t < 6 s -> samples 0..11
    assert np.allclose(out["video__hook"], np.arange(10).mean())  # t < 5 s -> samples 0..9
    assert out["video__present"][0] == 1.0


class FakeEncoder:
    feature_dims = {"text": (2, 3), "video": (2, 3)}

    def __init__(self):
        self.hooks = []

    def register_forward_pre_hook(self, fn):
        self.hooks.append(fn)
        enc = self

        class Handle:
            def remove(self):
                enc.hooks.remove(fn)
        return Handle()


class Batch:
    def __init__(self, data, segments):
        self.data, self.segments = data, segments


class FakeTribe:
    def __init__(self):
        self._model = FakeEncoder()

    def get_events_dataframe(self, video_path):
        return pd.DataFrame({"type": ["Video"], "start": [0.0], "duration": [8.0]})

    def predict(self, events, verbose=False):
        batch = Batch({"video": np.ones((1, 2, 3, 200), np.float32)}, [Seg(0.0, 100.0)])  # no speech
        for fn in list(self._model.hooks):
            fn(self._model, (batch,))
        return np.zeros((100, 4)), [Seg(float(t), 1.0) for t in range(100)]


def test_predict_captures_raw_and_roundtrip(tmp_path):
    ext = TribeExtractor.__new__(TribeExtractor)
    ext.model = FakeTribe()
    pred = ext.predict("v1", "x.mp4")
    assert pred.preds.shape[0] == 8 and set(pred.raw) == {"video__mean", "video__hook", "video__present"}
    assert not ext.model._model.hooks                            # hook removed afterwards
    pred.save(tmp_path / "v1.npz")
    again = TribePrediction.load(tmp_path / "v1.npz")
    assert np.allclose(again.raw["video__mean"], 1.0)


def test_raw_feature_table_fills_missing_modality(tmp_path):
    a = {"video__mean": np.ones(6, np.float32), "video__hook": np.ones(6, np.float32),
         "video__present": np.ones(1, np.float32), "text__mean": np.full(4, 2.0, np.float32),
         "text__hook": np.full(4, 2.0, np.float32), "text__present": np.ones(1, np.float32)}
    b = {k: v for k, v in a.items() if k.startswith("video")}   # nobody speaks in b
    TribePrediction("a", np.zeros((3, 2)), np.arange(3.0), 3.0, a).save(tmp_path / "a.npz")
    TribePrediction("b", np.zeros((3, 2)), np.arange(3.0), 3.0, b).save(tmp_path / "b.npz")
    TribePrediction("old", np.zeros((3, 2)), np.arange(3.0), 3.0).save(tmp_path / "old.npz")  # pre-0.8
    t = raw_feature_table(tmp_path).set_index("video_id")
    assert list(t.index) == ["a", "b"]
    assert t.loc["b", "raw:text:present"] == 0 and t.loc["a", "raw:text:present"] == 1
    assert t.loc["b", [c for c in t.columns if c.startswith("raw:text:mean")]].sum() == 0
    assert len([c for c in t.columns if c.startswith("raw:video:")]) == 6 + 6 + 1


def _synthetic_raw(manifest, ts, seed=0, dims=200):
    """Raw features that carry the same planted signal as the brain features, plus noise."""
    rng = np.random.default_rng(seed)
    sig = ts.groupby("video_id")[["valuation_mpfc", "salience_insula", "dorsal_attention"]].mean()
    w = rng.normal(size=(3, dims))
    x = sig.to_numpy() @ w + rng.normal(0, 3, (len(sig), dims))
    cols = [f"raw:video:mean:{i}" for i in range(dims)]
    out = pd.DataFrame(x, columns=cols)
    out.insert(0, "video_id", sig.index)
    out["raw:video:present"] = 1.0
    return out


def test_raw_section_in_report(tmp_path):
    manifest, ts = make_score_dataset(seed=12, n_creators=8, videos_per_creator=10)
    raw = _synthetic_raw(manifest, ts)
    run_score_training(manifest, ts, ["ecr"], tmp_path, hook_seconds=5, n_boot=50, n_perm=0, raw_features=raw)
    m = pd.read_csv(tmp_path / "raw_comparison_metrics.csv")
    assert {"raw", "raw_video", "brain", "baseline", "avg(raw,brain)"} <= set(m["feature_set"])
    assert m.set_index("feature_set").loc["raw", "gain_vs_baseline"] == 0
    report = (tmp_path / "report.md").read_text()
    assert "Raw-feature baseline (exploratory" in report and (tmp_path / "raw_comparison.png").exists()

    run_score_training(manifest, ts, ["ecr"], tmp_path / "few", hook_seconds=5, n_boot=50, n_perm=0,
                       raw_features=raw.head(10))
    assert "Skipped: only 10 videos" in (tmp_path / "few" / "report.md").read_text()


def test_cli_raw_from(tmp_path):
    manifest, ts = make_score_dataset(seed=13, n_creators=6, videos_per_creator=10)
    raw = _synthetic_raw(manifest, ts, dims=20)
    preds = tmp_path / "preds"
    preds.mkdir()
    for _, r in raw.iterrows():
        vec = r[[c for c in raw.columns if c.startswith("raw:video:mean")]].to_numpy(np.float32)
        TribePrediction(r.video_id, np.zeros((2, 2)), np.arange(2.0), 2.0,
                        {"video__mean": vec, "video__hook": vec, "video__present": np.ones(1, np.float32)}
                        ).save(preds / f"{r.video_id}.npz")
    manifest.to_csv(tmp_path / "m.csv", index=False)
    ts.to_csv(tmp_path / "ts.csv", index=False)
    main(["train-scores", "--manifest", str(tmp_path / "m.csv"), "--timeseries", str(tmp_path / "ts.csv"),
          "--targets", "ecr", "--n-boot", "50", "--n-perm", "5", "--cv-repeats", "2", "--raw-from", str(preds), "--out", str(tmp_path / "run")])
    assert (tmp_path / "run" / "raw_comparison_metrics.csv").exists()


def _synthetic_subcortical(ts, seed=0):
    """Region time series: the accumbens carries the planted valuation signal, the rest is noise."""
    from neuroengage.rois import SUBCORTICAL_COLUMNS

    rng = np.random.default_rng(seed)
    out = ts[["video_id", "t"]].copy()
    for c in SUBCORTICAL_COLUMNS:
        out[c] = rng.normal(size=len(ts))
    out["sub_accumbens"] = ts["valuation_mpfc"].to_numpy() + rng.normal(0, 0.1, len(ts))
    return out


def test_subcortical_section_in_report_and_cli(tmp_path):
    manifest, ts = make_score_dataset(seed=14, n_creators=8, videos_per_creator=10)
    sub = _synthetic_subcortical(ts)
    run_score_training(manifest, ts, ["ecr"], tmp_path, hook_seconds=5, n_boot=50, n_perm=0, subcortical_ts=sub)
    m = pd.read_csv(tmp_path / "subcortical_comparison_metrics.csv").set_index("feature_set")
    assert {"baseline", "brain", "subcortical", "accumbens_only", "ventricles (control)",
            "brain+subcortical", "avg(baseline,subcortical)"} <= set(m.index)
    assert m.loc["accumbens_only", "spearman"] > m.loc["ventricles (control)", "spearman"]
    corr = pd.read_csv(tmp_path / "subcortical_region_correlations.csv")
    assert len(corr) == 8 and {"rho_hook", "rho_mean"} <= set(corr.columns)
    report = (tmp_path / "report.md").read_text()
    assert "Predicted subcortical responses (exploratory" in report and "Region by region" in report

    run_score_training(manifest, ts, ["ecr"], tmp_path / "few", hook_seconds=5, n_boot=50, n_perm=0,
                       subcortical_ts=sub[sub["video_id"].isin(manifest["video_id"].head(10))])
    assert "Skipped: only 10 videos have subcortical" in (tmp_path / "few" / "report.md").read_text()

    # CLI: region time series are rebuilt from the saved predictions' subcortical voxels
    from neuroengage.rois import load_subcortical_masks

    masks, preds = load_subcortical_masks(), tmp_path / "preds"
    preds.mkdir()
    for vid, g in sub.groupby("video_id"):
        vox = np.zeros((len(g), 8808), np.float32)
        for name, mask in masks.items():
            vox[:, mask] = g[f"sub_{name}"].to_numpy(np.float32)[:, None]
        TribePrediction(str(vid), np.zeros((len(g), 2), np.float32), g["t"].to_numpy(float),
                        float(len(g)), None, None, vox).save(preds / f"{vid}.npz")
    manifest.to_csv(tmp_path / "m.csv", index=False)
    ts.to_csv(tmp_path / "ts.csv", index=False)
    main(["train-scores", "--manifest", str(tmp_path / "m.csv"), "--timeseries", str(tmp_path / "ts.csv"),
          "--targets", "ecr", "--n-boot", "50", "--n-perm", "0", "--subcortical-from", str(preds),
          "--out", str(tmp_path / "run")])
    again = pd.read_csv(tmp_path / "run" / "subcortical_comparison_metrics.csv").set_index("feature_set")
    assert abs(again.loc["subcortical", "spearman"] - m.loc["subcortical", "spearman"]) < 0.02


def _write_vertex_preds(folder, ts, n_vertices=120, seed=0):
    """Fake cortical predictions: the first 20 vertices carry the planted valuation signal."""
    rng = np.random.default_rng(seed)
    folder.mkdir(parents=True, exist_ok=True)
    for vid, g in ts.groupby("video_id"):
        y = rng.normal(0, 0.3, size=(len(g), n_vertices)).astype(np.float32)
        y[:, :20] += g["valuation_mpfc"].to_numpy(np.float32)[:, None]
        TribePrediction(str(vid), y, g["t"].to_numpy(float), float(len(g))).save(folder / f"{vid}.npz")


def test_vertex_section_in_report_and_cli(tmp_path):
    from neuroengage.vertex import load_vertex_features, save_vertex_features, vertex_frame, vertex_summaries

    manifest, ts = make_score_dataset(seed=15, n_creators=8, videos_per_creator=10)
    preds = tmp_path / "preds"
    _write_vertex_preds(preds, ts)
    feats = vertex_summaries(preds, hook_seconds=5)
    assert feats["mean"].shape == (len(manifest), 120) and feats["hook"].shape == feats["mean"].shape
    # same definitions as the network features: whole-video mean and mean of the first 5 s
    vid = feats["video_id"][0]
    g = ts[ts["video_id"] == vid].sort_values("t")
    one = TribePrediction.load(preds / f"{vid}.npz")
    assert np.allclose(feats["mean"][0], one.preds.mean(axis=0), atol=1e-6)
    assert np.allclose(feats["hook"][0], one.preds[(g["t"] < g["t"].min() + 5).to_numpy()].mean(axis=0), atol=1e-6)

    labels = np.array(["A"] * 20 + ["B"] * 90 + [""] * 10)
    path = save_vertex_features(tmp_path / "vf.npz", feats, labels=labels, hook_seconds=5)
    loaded = load_vertex_features(path, ids=set(manifest["video_id"].head(50)))
    assert len(loaded["video_id"]) == 50 and loaded["hook_seconds"] == 5
    frame = vertex_frame(load_vertex_features(path))
    assert {"vtx:mean:0", "vtx:hook:119", "area:mean:A", "area:hook:B"} <= set(frame.columns)
    assert not any(c.endswith(":") for c in frame.columns)  # unlabelled vertices form no area
    assert np.allclose(frame["area:mean:A"], feats["mean"][:, :20].mean(axis=1), atol=1e-5)

    raw = _synthetic_raw(manifest, ts)
    run_score_training(manifest, ts, ["ecr"], tmp_path / "out", hook_seconds=5, n_boot=50, n_perm=0,
                       raw_features=raw, vertex_features=load_vertex_features(path))
    m = pd.read_csv(tmp_path / "out" / "vertex_comparison_metrics.csv").set_index("feature_set")
    assert {"baseline", "brain", "networks (mean+hook)", "areas (mean+hook)", "vertices (mean+hook)",
            "avg(baseline,vertices)"} <= set(m.index)
    assert m.loc["brain", "gain_vs_baseline"] == 0  # gains are relative to the network summary
    assert m.loc["vertices (mean+hook)", "spearman"] > m.loc["baseline", "spearman"]
    vs_raw = pd.read_csv(tmp_path / "out" / "vertex_vs_raw_metrics.csv").set_index("feature_set")
    assert {"raw", "brain", "vertices (mean+hook)", "avg(raw,vertices)"} <= set(vs_raw.index)
    report = (tmp_path / "out" / "report.md").read_text()
    assert "Vertex-level brain predictions (exploratory" in report and "Against TRIBE's own inputs" in report
    assert "gain_vs_brain" in report and "gain_vs_raw" in report

    # a different opening window than the report's is refused, not silently mixed
    save_vertex_features(tmp_path / "vf3.npz", feats, hook_seconds=3)
    run_score_training(manifest, ts, ["ecr"], tmp_path / "mismatch", hook_seconds=5, n_boot=50, n_perm=0,
                       vertex_features=load_vertex_features(tmp_path / "vf3.npz"))
    assert "Skipped: the vertex summaries use a 3 s opening window" in (tmp_path / "mismatch" / "report.md").read_text()

    # CLI: vertex-features (area labels need tribev2: skipped here) then train-scores --vertex-from
    manifest.to_csv(tmp_path / "m.csv", index=False)
    ts.to_csv(tmp_path / "ts.csv", index=False)
    main(["vertex-features", "--preds", str(preds), "--manifest", str(tmp_path / "m.csv"),
          "--out", str(tmp_path / "cli_vf.npz"), "--no-areas"])
    main(["train-scores", "--manifest", str(tmp_path / "m.csv"), "--timeseries", str(tmp_path / "ts.csv"),
          "--targets", "ecr", "--n-boot", "50", "--n-perm", "0", "--vertex-from", str(tmp_path / "cli_vf.npz"),
          "--out", str(tmp_path / "run")])
    again = pd.read_csv(tmp_path / "run" / "vertex_comparison_metrics.csv").set_index("feature_set")
    assert "areas (mean+hook)" not in again.index
    assert abs(again.loc["vertices (mean+hook)", "spearman"] - m.loc["vertices (mean+hook)", "spearman"]) < 1e-6
