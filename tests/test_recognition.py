import shutil
import subprocess

import numpy as np
import pandas as pd
import pytest

from neuroengage.pipeline import run_score_training
from neuroengage.recognition import (
    SCENE_LABELS, extract_recognition_features, onscreen_text, parse_tesseract_tsv,
    recognition_feature_table,
)
from neuroengage.synthetic import make_score_dataset

needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")

TSV = "\t".join(["level", "page_num", "block_num", "par_num", "line_num", "word_num",
                 "left", "top", "width", "height", "conf", "text"]) + "\n" + "\n".join([
    "1\t1\t0\t0\t0\t0\t0\t0\t100\t200\t-1\t",
    "5\t1\t1\t1\t1\t1\t10\t10\t20\t10\t95.0\tWAIT",
    "5\t1\t1\t1\t1\t2\t40\t10\t20\t10\t91.0\tFOR",
    "5\t1\t1\t1\t1\t3\t70\t10\t20\t10\t30.0\tgarble",   # low confidence
    "5\t1\t1\t1\t1\t4\t90\t10\t5\t10\t96.0\t|",          # not a word
])


def test_parse_tesseract_tsv():
    words, area = parse_tesseract_tsv(TSV)
    assert words == ["WAIT", "FOR"] and abs(area - 400 / 20000) < 1e-9
    assert parse_tesseract_tsv("") == ([], 0.0)


class FakeRecognizer:
    """Stands in for CLIP: 'image' embedding = mean colour, text embedding = hashed letters."""

    def __init__(self):
        self.label_names = list(SCENE_LABELS)
        self.label_emb = np.eye(len(SCENE_LABELS), 8)

    def embed_images(self, frames):  # unit length, like CLIP's
        x = np.hstack([frames.reshape(len(frames), -1, 3).mean(axis=1) / 255, np.zeros((len(frames), 5))])
        return x / np.linalg.norm(x, axis=1, keepdims=True)

    def embed_text(self, texts):
        return np.array([[len(t) % 7, t.count("a"), 1, 0, 0, 0, 0, 0] for t in texts], float)

    def label_probs(self, emb):
        p = np.abs(emb @ self.label_emb.T) + 1e-3
        return p / p.sum(axis=1, keepdims=True)


def _video(path, color):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"color=c={color}:size=320x568:rate=10:d=7",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)], check=True)


@needs_ffmpeg
def test_extract_with_fake_ocr_and_model(tmp_path):
    for vid, color in (("1", "red"), ("2", "blue")):
        _video(tmp_path / f"{vid}.mp4", color)
    calls = []

    def fake_ocr(png):
        calls.append(len(png))
        return (["WAIT", "FOR", "IT"], 0.1) if len(calls) <= 3 else ([], 0.0)   # video 1 has text

    m = pd.DataFrame({"video_id": ["1", "2", "3"], "path": [str(tmp_path / "1.mp4"), str(tmp_path / "2.mp4"), "gone.mp4"],
                      "title": ["a cat video", None, "x"]})
    log = extract_recognition_features(m, tmp_path / "rec", FakeRecognizer(), workers=1, ocr=fake_ocr)
    assert log.set_index("video_id")["status"].to_dict() == {"1": "ok", "2": "ok", "3": "no_video"}
    assert all(n > 0 for n in calls)                                   # real PNG frames were decoded
    t = recognition_feature_table(tmp_path / "rec").set_index("video_id")
    assert t.loc["1", "rec:ocr_words_hook"] == 3 and t.loc["1", "rec:ocr_first_text_s"] == 0.5
    assert t.loc["2", "rec:ocr_words_hook"] == 0 and t.loc["2", "rec:has_ocr_text"] == 0
    assert t.loc["1", "rec:has_title_text"] == 1 and t.loc["2", "rec:has_title_text"] == 0
    assert t.loc["1", "recemb:image_mean:0"] > 0.8 and t.loc["2", "recemb:image_mean:2"] > 0.8   # red vs blue
    assert t.loc["2", "rec:visual_change_hook"] < 1e-6                 # a still colour never changes
    assert abs(sum(t.loc["1", f"rec:{k}_mean"] for k in SCENE_LABELS) - 1) < 1e-5
    # resumable: nothing is recomputed
    again = extract_recognition_features(m, tmp_path / "rec", FakeRecognizer(), workers=1, ocr=fake_ocr)
    assert (again["status"] != "ok").all()


@needs_ffmpeg
@pytest.mark.skipif(not shutil.which("tesseract"), reason="tesseract not installed")
def test_real_ocr_reads_overlay(tmp_path):
    fonts = subprocess.run(["fc-match", "-f", "%{file}", "DejaVu Sans:bold"], capture_output=True, text=True).stdout
    if not fonts:
        pytest.skip("no font for drawtext")
    vf = (f"drawbox=x=20:y=250:w=680:h=200:color=white:t=fill,"
          f"drawtext=fontfile={fonts}:text='WAIT FOR THE END':fontsize=52:fontcolor=black:x=50:y=320")
    path = tmp_path / "t.mp4"
    res = subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=gray:size=720x1280:rate=10:d=5",
                          "-vf", vf, "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)])
    if res.returncode != 0:
        pytest.skip("ffmpeg without drawtext")
    feats, text = onscreen_text(path)
    assert text == "WAIT FOR THE END" and feats["ocr_has_text_hook"] == 1 and feats["ocr_first_text_s"] == 0.5


def _synthetic_rec(manifest, ts, seed=0):
    rng = np.random.default_rng(seed)
    sig = ts.groupby("video_id")["valuation_mpfc"].mean()
    rows = {"video_id": sig.index}
    for k in SCENE_LABELS:
        rows[f"rec:{k}_hook"] = rng.dirichlet(np.ones(3))[0] + 0.1 * sig.to_numpy()
        rows[f"rec:{k}_mean"] = rng.random(len(sig))
    rows["rec:visual_change_hook"] = rng.random(len(sig))
    for k in ("ocr_words_hook", "ocr_has_text_hook", "ocr_text_area_hook", "ocr_first_text_s", "ocr_text_at_start",
              "has_ocr_text", "has_title_text"):
        rows[f"rec:{k}"] = rng.random(len(sig))
    for kind in ("image_hook", "image_mean", "ocr", "title"):
        for j in range(6):
            rows[f"recemb:{kind}:{j}"] = rng.normal(size=len(sig))
    return pd.DataFrame(rows)


def test_recognition_and_speech_sections_in_report(tmp_path):
    manifest, ts = make_score_dataset(seed=21, n_creators=8, videos_per_creator=10)
    rec = _synthetic_rec(manifest, ts)
    rng = np.random.default_rng(1)
    raw = pd.DataFrame({"video_id": manifest["video_id"].astype(str)})
    for j in range(8):
        raw[f"raw:video:mean:{j}"] = rng.normal(size=len(raw))
        raw[f"raw:text:mean:{j}"] = rng.normal(size=len(raw))
    raw["raw:video:present"] = 1.0
    raw["raw:text:present"] = (np.arange(len(raw)) % 4 != 0).astype(float)   # 75% of videos have speech
    run_score_training(manifest, ts, ["ecr"], tmp_path, hook_seconds=5, n_boot=50, n_perm=0,
                       raw_features=raw, recognition_features=rec)
    m = pd.read_csv(tmp_path / "recognition_comparison_metrics.csv")
    assert {"scene_labels", "onscreen_text", "onscreen_text_meaning", "title_meaning", "clip_image",
            "raw_video+clip_image", "avg(raw_video,clip_image)"} <= set(m["feature_set"])
    s = pd.read_csv(tmp_path / "speech_only_metrics.csv")
    assert {"brain_language_network", "raw_text (speech, Llama 3.2)"} <= set(s["feature_set"])
    report = (tmp_path / "report.md").read_text()
    assert "Recognition features: content put into words" in report and "60 of 80 videos have a speech" in report


@needs_ffmpeg
def test_embed_clips_matches_hook_embedding(tmp_path):
    from neuroengage.recognition import embed_clips, video_frames

    (tmp_path / "clips" / "sub").mkdir(parents=True)
    _video(tmp_path / "clips" / "0001.mp4", "red")
    _video(tmp_path / "clips" / "sub" / "0002.mp4", "blue")
    (tmp_path / "clips" / "notes.txt").write_text("not a video")
    rec = FakeRecognizer()
    table = embed_clips(tmp_path / "clips", rec, tmp_path / "emb.npz", hook_seconds=3, workers=1)
    assert table["id"].tolist() == ["0001", "0002"] and (table["n_frames"] == 3).all()
    d = np.load(tmp_path / "emb.npz")
    assert d["hook"].shape == (2, 8) and d["paths"].tolist() == ["0001.mp4", "sub/0002.mp4"]
    expected = rec.embed_images(video_frames(tmp_path / "clips" / "0001.mp4")[:3]).mean(axis=0)
    assert np.allclose(d["hook"][0], expected, atol=1e-6)        # same recipe as SnapUGC's image_hook


@needs_ffmpeg
def test_embed_clips_follows_symlinked_folders_and_explains_misses(tmp_path):
    import os
    from neuroengage.recognition import embed_clips

    real = tmp_path / "real"
    real.mkdir()
    _video(real / "0001.mp4", "red")
    (tmp_path / "input").mkdir()
    os.symlink(real, tmp_path / "input" / "linked")            # like /kaggle/input/<dataset>
    table = embed_clips(tmp_path / "input", FakeRecognizer(), tmp_path / "e.npz", hook_seconds=2, workers=1)
    assert table["id"].tolist() == ["0001"]

    (tmp_path / "packed").mkdir()
    (tmp_path / "packed" / "stimuli.zip").write_bytes(b"PK")
    with pytest.raises(FileNotFoundError, match=r"\.zip.*unzip"):
        embed_clips(tmp_path / "packed", FakeRecognizer(), tmp_path / "f.npz")
