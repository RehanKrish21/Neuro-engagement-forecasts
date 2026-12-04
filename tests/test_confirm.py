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
