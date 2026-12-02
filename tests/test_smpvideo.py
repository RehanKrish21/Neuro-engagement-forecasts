import shutil
import subprocess

import numpy as np
import pandas as pd
import pytest

from neuroengage.smpvideo import BASELINE_COLS, build_manifest, features_from_tables, fetch_openings


def _tables():
    meta = pd.DataFrame({
        "file_name": [f"USER{i:08d}/VIDEO{i:08d}.mp4" for i in range(40)],
        "pid": [f"POST{i}" for i in range(40)], "uid": [f"USER{i % 30:08d}" for i in range(40)],
        "vid": [f"VIDEO{i:08d}" for i in range(40)],
        "post_content": ["a,b,fyp"] * 20 + [""] * 20, "post_time": ["2023-07-29 18:21"] * 40,
        "popularity": np.linspace(2, 12, 40), "video_height": 1024, "video_duration": 30,
        "music_title": ["original sound - x"] * 10 + ["Some song"] * 30,
    })
    users = pd.DataFrame({"uid": [f"USER{i:08d}" for i in range(29)],      # one creator missing
                          "user_follower_count": np.arange(29) * 1000, "user_likes_count": 5,
                          "user_video_count": 3, "user_following_count": 1})
    posts = pd.DataFrame({"pid": [f"POST{i}" for i in range(40)], "post_text_language": "en", "post_location": "US"})
    return meta, users, posts


def test_features_and_manifest(tmp_path):
    t = features_from_tables(*_tables())
    assert len(t) == 40 and t["video_id"].str.startswith("VIDEO").all()
    assert t["hf_file"].iloc[0] == "video_file/train/USER00000000/VIDEO00000000.mp4"
    assert t.loc[0, "n_hashtags"] == 3 and t.loc[39, "n_hashtags"] == 0
    assert t["original_sound"].sum() == 10 and t.loc[0, "post_hour"] == 18
    assert t[BASELINE_COLS].notna().all().all()                         # missing creator stats filled ...
    assert t["user_stats_missing"].sum() == 1                           # ... and flagged (USER29: video 29)
    m = build_manifest(t, tmp_path / "open", n=10, seed=0, include_ids={"VIDEO00000005"})
    assert len(m) == 10 and "VIDEO00000005" in set(m["video_id"])
    assert m["popularity"].max() - m["popularity"].min() > 6             # spread across the range
    assert m["path"].iloc[0].endswith(".mp4")


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")
def test_fetch_openings_cuts_and_cleans(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=size=160x284:rate=10:d=20",
                    "-c:v", "libx264", "-g", "10", "-pix_fmt", "yuv420p", str(src / "full.mp4")], check=True)
    fetched = []

    def fake_download(name):  # copy like hf_hub_download would, into the temp cache
        dest = tmp_path / "open" / ".full" / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(src / "full.mp4", dest)
        fetched.append(dest)
        return str(dest)

    m = pd.DataFrame({"video_id": ["V1", "V2"], "hf_file": ["video_file/train/U/V1.mp4", "video_file/train/U/V2.mp4"],
                      "path": [str(tmp_path / "open" / "V1.mp4"), str(tmp_path / "open" / "V2.mp4")]})
    log = fetch_openings(m, seconds=5, workers=2, download=fake_download)
    assert set(log["status"]) == {"ok"}
    dur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                                str(tmp_path / "open" / "V1.mp4")], capture_output=True, text=True).stdout)
    assert 4.5 <= dur <= 6.5                                             # opening only (keyframe-aligned)
    assert not any(f.exists() for f in fetched) and not (tmp_path / "open" / ".full").exists()
    assert set(fetch_openings(m, seconds=5, download=fake_download)["status"]) == {"exists"}


def test_creator_grouped_scores_never_split_a_creator(tmp_path):
    from neuroengage.modeling import evaluate_video_model
    from neuroengage.pipeline import run_score_training
    from neuroengage.synthetic import make_score_dataset

    manifest, ts = make_score_dataset(seed=11, n_creators=30, videos_per_creator=4)
    manifest["uid"] = [f"U{i // 4}" for i in range(len(manifest))]   # 4 videos per creator
    res = run_score_training(manifest, ts, ["ecr"], tmp_path, group_col="uid", hook_seconds=5,
                             n_boot=50, n_perm=5, cv_repeats=2)
    assert res["info"]["group_col"] == "uid" and (tmp_path / "sensitivity.csv").exists()
    # the folds themselves: every creator's videos land in exactly one test fold
    data = manifest.merge(ts.groupby("video_id")["visual_early"].mean().rename("x").reset_index(), on="video_id")
    oof = evaluate_video_model(data, "ecr", {"baseline": ["x"]}, group_col="uid").oof_predictions
    assert oof["pred__baseline"].notna().all() and len(oof) == len(data)
    from sklearn.model_selection import GroupKFold
    for tr, te in GroupKFold(5).split(data, groups=data["uid"]):
        assert not set(data["uid"].iloc[tr]) & set(data["uid"].iloc[te])
