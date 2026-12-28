import numpy as np
import pandas as pd
import pytest

from neuroengage.confirm import (
    FROZEN_PATH, HOOK_DIRECTIONS, build_features, load_frozen, report, run_confirmation, used_ids,
)
from neuroengage.modeling import make_model


def test_frozen_file_checksum_and_refusal(tmp_path):
    fz = load_frozen()
    assert set(fz["models"]) >= {"metadata", "clip_image", "scene_labels", "audio_ast", "title_meaning", "onscreen_text"}
    tampered = tmp_path / "f.joblib"
    tampered.write_bytes(FROZEN_PATH.read_bytes() + b"x")
    with pytest.raises(ValueError, match="not the frozen model file"):
        load_frozen(tampered)
    assert len(used_ids()) >= 1500 and set(fz["train_ids"]) <= used_ids()


RECIPES = {
    "metadata": {"manifest": ["duration_s", "title_n_words", "has_description"], "model": "ridge"},
    "scene_labels": {"rec_prefix": ["lab__"], "model": "ridge"},
    "clip_image": {"rec_keys": ["emb__image_hook"], "rec_prefix": ["lab__"], "model": "ridge"},
    "onscreen_text": {"rec_prefix": ["ocr__ocr_"], "model": "ridge"},
    "title_meaning": {"rec_keys": ["emb__title"], "model": "ridge"},
    "audio_ast": {"aud_keys": ["emb__hook"], "model": "ridge"},
}


def _videos(n, seed, prefix):
    rng = np.random.default_rng(seed)
    y = rng.uniform(0.1, 0.9, n)
    rec, aud = {}, {}
    for i in range(n):
        signal = y[i] - 0.5
        lab = {f"lab__{k}": np.float32(rng.random() + (2 * signal if k == "meme_hook" else 0))
               for k in ("meme_hook", "sports_hook", "food_hook", "dark_hook")}
        rec[f"{prefix}{i}"] = {**lab, "emb__image_hook": (rng.normal(size=8) + 3 * signal).astype(np.float32),
                               "emb__title": rng.normal(size=4).astype(np.float32),
                               "ocr__ocr_words_hook": np.float32(rng.random())}
        aud[f"{prefix}{i}"] = {"emb__hook": (rng.normal(size=6) + signal).astype(np.float32),
                               "desc__silence_frac_first2s": np.float32(rng.random() - signal)}
    man = pd.DataFrame({"video_id": [f"{prefix}{i}" for i in range(n)], "ecr": y, "path": "x",
                        "duration_s": rng.integers(5, 60, n).astype(float),
                        "title_n_words": rng.integers(0, 10, n), "has_description": rng.integers(0, 2, n)})
    return man, rec, aud


def test_confirmation_scores_claims(tmp_path):
    man, rec, aud = _videos(300, 0, "TRAIN")
    models = {}
    for name, r in RECIPES.items():
        X = np.stack([build_features(r, rec[v], aud[v], row) for v, (_, row) in zip(man.video_id, man.iterrows())])
        models[name] = make_model(r["model"]).fit(X, man.ecr)
    frozen = {"models": models, "recipes": RECIPES, "train_ids": list(man.video_id)}

    new, rec2, aud2 = _videos(250, 1, "NEW")
    for d, data in (("rec", rec2), ("aud", aud2)):
        (tmp_path / d).mkdir()
        for v, row in data.items():
            np.savez(tmp_path / d / f"{v}.npz", **row)
    res = run_confirmation(new, tmp_path / "rec", tmp_path / "aud", frozen=frozen, n_boot=200)
    v = res["verdicts"]
    assert res["n_videos"] == 250
    assert v["A1 CLIP image > metadata"] == "confirmed"               # image signal planted, metadata is noise
    assert v["A4 words add nothing beyond metadata"] == "confirmed"   # title/OCR carry no signal
    hooks = res["hook_directions"].set_index("feature")
    assert hooks.loc["meme_hook", "as_predicted"] and hooks.loc["silence_frac_first2s", "as_predicted"]
    assert len(hooks) == len(HOOK_DIRECTIONS) and "Locked confirmation" in report(res)

    with pytest.raises(ValueError, match="already used"):                # a used video sneaks in
        run_confirmation(pd.concat([new, man.head(1)]), tmp_path / "rec", tmp_path / "aud", frozen=frozen)


# ---- Tier B: the brain claims ---------------------------------------------------------------

def _brain_setup(n_new=260, seed=3):
    """A frozen 'brain' model trained on synthetic videos, and a fresh synthetic Tier A table."""
    from neuroengage.features import video_features
    from neuroengage.synthetic import make_score_dataset

    man, ts = make_score_dataset(seed=seed, n_creators=30, videos_per_creator=10)
    vf = video_features(ts, hook_seconds=5).set_index("video_id")
    cols = [c for c in vf.columns if "__" in c]
    frozen = {"models": {"brain": make_model("ridge").fit(vf.loc[man.video_id, cols].to_numpy(float), man.ecr)},
              "brain_cols": cols, "train_ids": list(man.video_id.astype(str))}
    new, ts_new = make_score_dataset(seed=seed + 1, n_creators=n_new // 10, videos_per_creator=10)
    ids = {v: f"NEW{i:04d}" for i, v in enumerate(new.video_id)}
    ts_new = ts_new.assign(video_id=ts_new.video_id.map(ids))
    rng = np.random.default_rng(seed)
    tier = pd.DataFrame({"video_id": [ids[v] for v in new.video_id], "y_true": new.ecr.to_numpy(float),
                         "pred__metadata": rng.normal(size=len(new)),                      # metadata: noise
                         "pred__clip_image": new.ecr.to_numpy(float) + rng.normal(0, 0.02, len(new))})  # CLIP: near-perfect
    return frozen, tier, ts_new


def test_tier_b_is_not_scored_until_every_video_was_tried():
    from neuroengage.confirm import brain_report, run_brain_confirmation

    frozen, tier, ts = _brain_setup()
    missing = list(tier.video_id[:7])
    partial = ts[~ts.video_id.isin(missing)]
    res = run_brain_confirmation(partial, frozen=frozen, tier_a=tier, n_boot=100, min_videos=200)
    assert res["scored"] is False and res["n_pending"] == 7 and "verdicts" not in res and "predictions" not in res
    text = brain_report(res)
    assert "Not scored yet" in text and "No statistic was computed" in text

    # some videos are recorded as unavailable, but others are still waiting: still nothing
    res = run_brain_confirmation(partial, unavailable=set(missing[:3]), frozen=frozen, tier_a=tier, min_videos=200)
    assert res["scored"] is False and res["n_pending"] == 4 and res["n_unavailable"] == 3

    # every missing video was tried and failed: scored on the rest
    res = run_brain_confirmation(partial, unavailable=set(missing), frozen=frozen, tier_a=tier, n_boot=200, min_videos=200)
    assert res["scored"] and res["n_videos"] == len(tier) - 7 and res["n_unavailable"] == 7
    v = res["verdicts"]
    assert v["B1 predicted brain responses forecast the hook"] == "confirmed"   # signal planted in the brain features
    assert v["B2 brain adds to metadata"] == "confirmed"                         # metadata is noise here
    assert v["B3 CLIP image > brain"] == "confirmed"                             # CLIP is near-perfect here
    assert len(v) == 3   # B4 needs no TRIBE run and is scored on its own
    assert set(res["predictions"].columns) >= {"pred__brain", "pred__avg(metadata,brain)", "pred__metadata"}
    assert "Tier B" in brain_report(res) and "B3: CLIP image vs brain" in brain_report(res)

    # too few videos with predictions: reported as not completed, not scored
    res = run_brain_confirmation(partial, unavailable=set(missing), frozen=frozen, tier_a=tier, min_videos=len(tier))
    assert res["scored"] is False and "rule needs" in res["reason"]

    with pytest.raises(ValueError, match="already used"):  # a training video in the confirmation set
        run_brain_confirmation(ts, frozen={**frozen, "train_ids": [tier.video_id[0]]}, tier_a=tier)


def _bmd_files(tmp_path, dim=16, seed=0):
    """Synthetic BOLD Moments embeddings and NAcc targets with a planted linear relation."""
    rng = np.random.default_rng(seed)
    keys = [f"{i:04d}" for i in range(1, 1103)]
    w = rng.normal(size=dim)
    emb = rng.normal(size=(1102, dim)).astype(np.float32)
    nacc = (emb @ w + rng.normal(0, 2.0, 1102)).astype(np.float32)
    np.savez(tmp_path / "targets.npz", train_keys=np.array(keys[:1000]), train_nacc=nacc[:1000],
             test_keys=np.array(keys[1000:]), test_nacc=nacc[1000:],
             mit_stems=np.array([f"clip-{k}" for k in keys]), mit_keys=np.array(keys))
    # scanner clips are named by MiT file name; re-encoded copies and localizer clips must be ignored
    paths = [f"/in/stimuli/{'train' if i < 1000 else 'test'}/clip-{k}.mp4" for i, k in enumerate(keys)]
    ids = [f"clip-{k}" for k in keys]
    paths += ["/in/stimuli/mp4_h264/0001.mp4", "/in/stimuli/localizer/0002.mp4"]
    ids += ["0001", "0002"]
    hook = np.vstack([emb, rng.normal(size=(2, dim)).astype(np.float32) * 50])
    np.savez(tmp_path / "bmd.npz", paths=np.array(paths), ids=np.array(ids), hook=hook)
    return w, emb, nacc


def test_nacc_readout_refit_and_b4(tmp_path):
    from scipy.stats import pearsonr
    from sklearn.linear_model import RidgeCV

    from neuroengage.confirm import NACC_READOUT_R, fit_nacc_readout, nacc_report, run_nacc_confirmation

    w, emb, nacc = _bmd_files(tmp_path)
    model, r, n_train = fit_nacc_readout(tmp_path / "bmd.npz", tmp_path / "targets.npz", expected_r=None)
    ref = RidgeCV(alphas=np.logspace(-2, 4, 25)).fit(emb[:1000], nacc[:1000])       # the recipe, spelled out
    assert n_train == 1000 and np.allclose(model.coef_, ref.coef_) and model.alpha_ == ref.alpha_
    assert abs(r - pearsonr(ref.predict(emb[1000:]), nacc[1000:])[0]) < 1e-9
    fit_nacc_readout(tmp_path / "bmd.npz", tmp_path / "targets.npz", expected_r=r)  # reproduces: accepted
    with pytest.raises(ValueError, match="not the same readout"):
        fit_nacc_readout(tmp_path / "bmd.npz", tmp_path / "targets.npz", expected_r=r + 0.05)
    with pytest.raises(ValueError, match="not the same readout"):                    # the real recorded value
        fit_nacc_readout(tmp_path / "bmd.npz", tmp_path / "targets.npz", expected_r=NACC_READOUT_R)

    frozen, tier, ts = _brain_setup()
    rng = np.random.default_rng(1)
    rec = tmp_path / "rec"
    rec.mkdir()
    for vid, y in zip(tier.video_id, tier.y_true):   # predicted NAcc falls as ECR rises
        np.savez(rec / f"{vid}.npz", emb__image_hook=(rng.normal(size=16) - 6 * (y - 0.5) * w / (w @ w) ** 0.5).astype(np.float32))
    kw = {"targets_path": tmp_path / "targets.npz", "expected_r": r}
    res = run_nacc_confirmation(rec, tmp_path / "bmd.npz", tier_a=tier, n_boot=200, min_videos=200, **kw)
    assert res["scored"] and res["verdict"] == "confirmed" and res["ci_hi"] < 0 and res["n_videos"] == len(tier)
    assert "**confirmed**" in nacc_report(res)
    # a readout that does not reproduce the recorded value is not applied: nothing is computed
    res2 = run_nacc_confirmation(rec, tmp_path / "bmd.npz", tier_a=tier, min_videos=200, **{**kw, "expected_r": r + 0.05})
    assert res2["scored"] is False and "not the same readout" in res2["reason"] and "predictions" not in res2
    assert "No statistic was computed" in nacc_report(res2)
    # too few videos with an embedding
    res3 = run_nacc_confirmation(rec, tmp_path / "bmd.npz", tier_a=tier, min_videos=len(tier) + 1, **kw)
    assert res3["scored"] is False and "rule needs" in res3["reason"]


def test_b4_command_scores_and_writes_files(tmp_path, monkeypatch, capsys):
    import json

    import neuroengage.confirm as confirm
    from neuroengage.cli import main

    w, emb, nacc = _bmd_files(tmp_path)
    _, r, _ = confirm.fit_nacc_readout(tmp_path / "bmd.npz", tmp_path / "targets.npz", expected_r=None)
    _, tier, _ = _brain_setup()
    tier.to_csv(tmp_path / "tier.csv", index=False)
    rng = np.random.default_rng(2)
    (tmp_path / "rec").mkdir()
    for vid in tier.video_id:   # embeddings unrelated to ECR
        np.savez(tmp_path / "rec" / f"{vid}.npz", emb__image_hook=rng.normal(size=16).astype(np.float32))
    monkeypatch.setattr(confirm, "NACC_TARGETS_PATH", tmp_path / "targets.npz")
    monkeypatch.setattr(confirm, "NACC_READOUT_R", r)
    monkeypatch.setattr(confirm, "TIER_A_PATH", tmp_path / "tier.csv")
    monkeypatch.setattr(confirm, "MIN_TIER_B_VIDEOS", 200)
    main(["confirm-snapugc-nacc", "--recognition-dir", str(tmp_path / "rec"), "--bmd-emb", str(tmp_path / "bmd.npz"),
          "--n-boot", "200", "--out", str(tmp_path / "b4")])
    status = json.loads((tmp_path / "b4" / "tier_b4_status.json").read_text())
    assert status["scored"] and status["verdict"] == "inconclusive" and status["ci_lo"] < 0 < status["ci_hi"]
    assert len(pd.read_csv(tmp_path / "b4" / "tier_b4_predictions.csv")) == len(tier)
    assert "claim B4" in (tmp_path / "b4" / "tier_b4_report.md").read_text() and "inconclusive" in capsys.readouterr().out


def test_tier_b_shipped_data_and_cli(tmp_path, capsys):
    import json
    from pathlib import Path

    from neuroengage.cli import main
    from neuroengage.confirm import NACC_TARGETS_PATH, confirm_ids, tier_a_table
    from neuroengage.synthetic import make_score_dataset

    repo = Path(__file__).parents[1]
    published = pd.read_csv(repo / "docs/results/confirmation/confirmation_predictions.csv", dtype={"video_id": str})
    tier = tier_a_table()
    assert len(tier) == 595 and not (confirm_ids() & used_ids())
    pd.testing.assert_frame_equal(tier, published[list(tier.columns)])       # exactly what Tier A published
    with np.load(NACC_TARGETS_PATH) as t, np.load(repo / "analysis/bold_moments/data/bmd_roi_responses.npz") as d:
        subs = sorted({k.split("__")[0] for k in d.files if k.startswith("sub-")})
        group = np.stack([d[f"{s}__train__nacc"].mean(axis=1) for s in subs]).mean(axis=0)
        assert np.array_equal(t["train_nacc"], group) and len(t["test_nacc"]) == 102 and len(t["mit_stems"]) == 1102

    # CLI with the real frozen model: partial coverage gives a status file and no statistics
    _, ts = make_score_dataset(seed=5, n_creators=4, videos_per_creator=10)
    ids = dict(zip(ts.video_id.unique(), tier.video_id[:40]))
    ts.assign(video_id=ts.video_id.map(ids)).to_csv(tmp_path / "ts.csv", index=False)
    main(["confirm-snapugc-brain", "--timeseries", str(tmp_path / "ts.csv"), "--out", str(tmp_path / "out")])
    status = json.loads((tmp_path / "out" / "tier_b_status.json").read_text())
    assert status["scored"] is False and status["n_with_brain"] == 40 and status["n_pending"] == 555
    assert not (tmp_path / "out" / "tier_b_report.md").exists() and "Not scored yet" in capsys.readouterr().out

    # B4 command: synthetic embeddings cannot reproduce the recorded readout, so it refuses to score
    _bmd_files(tmp_path)
    (tmp_path / "rec").mkdir()
    main(["confirm-snapugc-nacc", "--recognition-dir", str(tmp_path / "rec"), "--bmd-emb", str(tmp_path / "bmd.npz"),
          "--out", str(tmp_path / "b4")])
    b4 = json.loads((tmp_path / "b4" / "tier_b4_status.json").read_text())
    assert b4["scored"] is False and not (tmp_path / "b4" / "tier_b4_report.md").exists()
