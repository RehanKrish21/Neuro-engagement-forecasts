"""Recognition features: what a video *shows* and *says in writing*, put into words.

TRIBE's language input only covers spoken words (a speech transcript), and its
video input (V-JEPA 2) is a purely visual representation. Two things it never
sees as language:

* **On-screen text** (captions, overlays, "wait for it..."), very common in
  short videos. Read with Tesseract OCR from frames in the first seconds:
  how much text there is, how early it appears, and what it says (embedded
  with CLIP's text encoder).
* **Named content.** CLIP, a vision-language model trained on 400M captioned
  images, scores each second of the video against plain-language
  descriptions ("a close-up of a person's face", "food or cooking", ...).
  That gives interpretable "what's on screen" features, plus a CLIP image
  embedding of the opening and of the whole video.

Also embeds the video's **title** (from SnapUGC's metadata) with the same text
encoder, since the metadata baseline only counts the title's words.

Frames are decoded with ffmpeg; OCR shells out to the ``tesseract`` binary
(``apt-get install tesseract-ocr``), so no extra Python packages are needed.
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

CLIP_MODEL = "openai/clip-vit-base-patch16"
FRAME_SIZE = 224
MAX_SECONDS = 60
HOOK_SECONDS = 5
OCR_TIMES = (0.5, 2.0, 4.0)       # seconds sampled for on-screen text
OCR_HEIGHT = 720
OCR_MIN_CONF = 60
SCENE_LABELS = {  # feature name -> description CLIP compares each frame with
    "face_closeup": "a close-up of a person's face",
    "talking_to_camera": "a person talking to the camera",
    "group_of_people": "a group of people",
    "dancing": "people dancing",
    "child": "a baby or a young child",
    "animal": "an animal or a pet",
    "food": "food or cooking",
    "vehicle": "a car or another vehicle",
    "sports": "people playing sports",
    "nature": "a landscape or nature scene",
    "indoors": "the inside of a room",
    "text_heavy": "a screenshot or an image with a lot of text",
    "video_game": "a video game",
    "product": "a product being shown",
    "dark": "a dark night-time scene",
    "meme": "a meme",
}


def video_frames(path: str | Path, size: int = FRAME_SIZE, max_seconds: int = MAX_SECONDS,
                 timeout: float = 300.0) -> np.ndarray:
    """One centre-cropped ``size`` x ``size`` RGB frame per second, ``(T, size, size, 3)`` uint8."""
    vf = f"fps=1,scale={size}:{size}:force_original_aspect_ratio=increase,crop={size}:{size}"
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-t", str(max_seconds), "-vf", vf,
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    try:
        res = subprocess.run(cmd, capture_output=True, timeout=timeout)
    except (subprocess.TimeoutExpired, FileNotFoundError) as exc:
        logger.warning("ffmpeg failed on %s: %s", path, exc)
        return np.zeros((0, size, size, 3), np.uint8)
    n = len(res.stdout) // (size * size * 3)
    return np.frombuffer(res.stdout[: n * size * size * 3], np.uint8).reshape(n, size, size, 3).copy()


def _frame_png(path: str | Path, t: float, height: int = OCR_HEIGHT) -> bytes:
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-ss", f"{t:.2f}", "-i", str(path), "-frames:v", "1",
           "-vf", f"scale=-2:{height}", "-f", "image2pipe", "-vcodec", "png", "-"]
    try:
        return subprocess.run(cmd, capture_output=True, timeout=60).stdout
    except (subprocess.TimeoutExpired, FileNotFoundError):
        return b""


def parse_tesseract_tsv(tsv: str, min_conf: float = OCR_MIN_CONF) -> tuple[list[str], float]:
    """Confident words and the share of the image their boxes cover, from Tesseract TSV output."""
    lines = tsv.strip().splitlines()
    if len(lines) < 2:
        return [], 0.0
    header = lines[0].split("\t")
    col = {name: i for i, name in enumerate(header)}
    words, area, page = [], 0.0, None
    for line in lines[1:]:
        f = line.split("\t")
        if len(f) < len(header):
            continue
        level = int(f[col["level"]])
        if level == 1:
            page = float(f[col["width"]]) * float(f[col["height"]])
        if level != 5:
            continue
        text = f[col["text"]].strip()
        if float(f[col["conf"]]) < min_conf or sum(ch.isalnum() for ch in text) < 2:
            continue
        words.append(text)
        area += float(f[col["width"]]) * float(f[col["height"]])
    return words, (area / page if page else 0.0)


def ocr_image(png: bytes, modes: tuple[str, ...] = ("3", "11")) -> tuple[list[str], float]:
    """Run Tesseract on one PNG image; keep the page-segmentation mode that finds the most words.

    Neither mode is reliable alone on video frames: automatic layout (3) misses
    scattered captions, sparse-text mode (11) can miss a caption box on a flat
    background.
    """
    if not png:
        return [], 0.0
    env = {**os.environ, "OMP_THREAD_LIMIT": "1"}  # we parallelise across videos instead
    best: tuple[list[str], float] = ([], 0.0)
    for psm in modes:
        try:
            res = subprocess.run(["tesseract", "stdin", "stdout", "--psm", psm, "tsv"], input=png,
                                 capture_output=True, timeout=60, env=env)
        except (subprocess.TimeoutExpired, FileNotFoundError) as exc:
            logger.warning("tesseract failed: %s", exc)
            continue
        found = parse_tesseract_tsv(res.stdout.decode("utf-8", "replace"))
        if len(found[0]) > len(best[0]):
            best = found
    return best


def onscreen_text(path: str | Path, times: tuple[float, ...] = OCR_TIMES,
                  ocr=ocr_image) -> tuple[dict[str, float], str]:
    """On-screen text features for the opening, plus the text itself (words in reading order)."""
    per_frame = [ocr(_frame_png(path, t)) for t in times]
    n_words = [len(w) for w, _ in per_frame]
    has = [n >= 2 for n in n_words]
    seen: dict[str, None] = {}
    for words, _ in per_frame:
        for w in words:
            seen.setdefault(w, None)
    feats = {
        "ocr_words_hook": float(np.mean(n_words)),
        "ocr_has_text_hook": float(np.mean(has)),
        "ocr_text_area_hook": float(np.mean([a for _, a in per_frame])),
        "ocr_first_text_s": float(next((t for t, h in zip(times, has) if h), HOOK_SECONDS)),
        "ocr_text_at_start": float(has[0]),
    }
    return feats, " ".join(seen)


def _tensor(out):
    """transformers versions differ: get_*_features returns a tensor or an output object."""
    if hasattr(out, "shape"):
        return out
    for name in ("image_embeds", "text_embeds", "pooler_output"):
        if getattr(out, name, None) is not None:
            return getattr(out, name)
    raise TypeError(f"Unexpected CLIP output {type(out).__name__}")


class Recognizer:
    """CLIP image/text embeddings and zero-shot scene labels."""

    def __init__(self, model_name: str = CLIP_MODEL, device: str = "auto") -> None:
        import torch
        from transformers import CLIPModel, CLIPProcessor

        self.torch = torch
        self.device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        self.processor = CLIPProcessor.from_pretrained(model_name)
        self.model = CLIPModel.from_pretrained(model_name).to(self.device).eval()
        self.label_names = list(SCENE_LABELS)
        self.label_emb = self.embed_text(list(SCENE_LABELS.values()))
        self.scale = float(self.model.logit_scale.exp().item())

    def _norm(self, x):
        x = _tensor(x).float()
        return (x / x.norm(dim=-1, keepdim=True).clamp_min(1e-8)).cpu().numpy()

    def embed_images(self, frames: np.ndarray, batch: int = 64) -> np.ndarray:
        out = []
        for i in range(0, len(frames), batch):
            inputs = self.processor(images=list(frames[i:i + batch]), return_tensors="pt").to(self.device)
            with self.torch.no_grad():
                out.append(self._norm(self.model.get_image_features(**inputs)))
        return np.concatenate(out) if out else np.zeros((0, self.label_emb.shape[1]), np.float32)

    def embed_text(self, texts: list[str]) -> np.ndarray:
        inputs = self.processor(text=texts, return_tensors="pt", padding=True, truncation=True).to(self.device)
        with self.torch.no_grad():
            return self._norm(self.model.get_text_features(**inputs))

    def label_probs(self, image_emb: np.ndarray) -> np.ndarray:
        """Zero-shot probabilities over SCENE_LABELS for each frame (rows sum to 1)."""
        logits = self.scale * image_emb @ self.label_emb.T
        logits -= logits.max(axis=1, keepdims=True)
        p = np.exp(logits)
        return p / p.sum(axis=1, keepdims=True)


def recognition_features(frames: np.ndarray, ocr_feats: dict[str, float], ocr_text: str, title: str,
                         rec: Recognizer) -> dict[str, np.ndarray]:
    """All arrays saved for one video (keys ``lab__``, ``ocr__``, ``emb__``)."""
    data: dict[str, np.ndarray] = {f"ocr__{k}": np.float32(v) for k, v in ocr_feats.items()}
    dim = rec.label_emb.shape[1]
    if len(frames):
        img = rec.embed_images(frames)
        probs = rec.label_probs(img)
        hook = slice(0, min(HOOK_SECONDS, len(frames)))
        for j, name in enumerate(rec.label_names):
            data[f"lab__{name}_hook"] = np.float32(probs[hook, j].mean())
            data[f"lab__{name}_mean"] = np.float32(probs[:, j].mean())
        # how much the picture changes in the opening (1 - similarity of consecutive seconds)
        sims = (img[1:HOOK_SECONDS] * img[: HOOK_SECONDS - 1]).sum(axis=1) if len(img) > 1 else np.ones(1)
        data["lab__visual_change_hook"] = np.float32(1 - sims.mean())
        data["emb__image_hook"] = img[hook].mean(axis=0).astype(np.float32)
        data["emb__image_mean"] = img.mean(axis=0).astype(np.float32)
    for kind, text in (("ocr", ocr_text.strip()), ("title", (title or "").strip())):
        # meaning of the on-screen text / title in CLIP's text space (zeros + flag 0 if there is none)
        data[f"emb__{kind}"] = rec.embed_text([text])[0].astype(np.float32) if text else np.zeros(dim, np.float32)
        data[f"ocr__has_{kind}_text"] = np.float32(bool(text))
    return data


def extract_recognition_features(
    manifest: pd.DataFrame,
    out_dir: str | Path,
    recognizer: Recognizer,
    overwrite: bool = False,
    workers: int | None = None,
    ocr=ocr_image,
) -> pd.DataFrame:
    """Write ``<out_dir>/<video_id>.npz`` for every manifest video on disk (resumable).

    Frame decoding and OCR run in ``workers`` threads (CPU); CLIP runs on the GPU
    in the main thread as videos become ready.
    """
    if ocr is ocr_image and not shutil.which("tesseract"):
        raise RuntimeError("tesseract not found: apt-get install -y tesseract-ocr")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    titles = manifest["title"].fillna("").astype(str) if "title" in manifest else pd.Series("", manifest.index)
    todo, rows = [], []
    for row, title in zip(manifest.itertuples(index=False), titles):
        vid, path = str(row.video_id), Path(row.path)
        if (out_dir / f"{vid}.npz").exists() and not overwrite:
            rows.append({"video_id": vid, "status": "exists"})
        elif not path.is_file():
            rows.append({"video_id": vid, "status": "no_video"})
        else:
            todo.append((vid, path, title))

    def prepare(item):
        vid, path, title = item
        try:
            feats, text = onscreen_text(path, ocr=ocr)
            return vid, video_frames(path), feats, text, title, None
        except Exception as exc:  # corrupt file etc.
            return vid, None, None, None, None, exc

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers or max(1, (os.cpu_count() or 2))) as pool:
        for i, (vid, frames, feats, text, title, exc) in enumerate(pool.map(prepare, todo), 1):
            try:
                if exc is not None:
                    raise exc
                data = recognition_features(frames, feats, text, title, recognizer)
                tmp = out_dir / f".{vid}.npz.tmp"
                with open(tmp, "wb") as fh:
                    np.savez_compressed(fh, **data)
                os.replace(tmp, out_dir / f"{vid}.npz")
                rows.append({"video_id": vid, "status": "ok" if len(frames) else "no_frames"})
            except Exception as e:
                logger.warning("Recognition features failed for %s: %s", vid, e)
                rows.append({"video_id": vid, "status": f"error: {type(e).__name__}"})
            if i % 50 == 0 or i == len(todo):
                logger.info("Recognition features %d/%d (%.0f s)", i, len(todo), time.time() - t0)
    return pd.DataFrame(rows)


VIDEO_SUFFIXES = (".mp4", ".webm", ".mov", ".avi", ".mkv", ".m4v")


def embed_clips(
    videos_dir: str | Path,
    recognizer: Recognizer,
    out_path: str | Path,
    hook_seconds: int = HOOK_SECONDS,
    workers: int | None = None,
) -> pd.DataFrame:
    """CLIP image embedding of every video under ``videos_dir`` (searched recursively).

    Per clip, the per-second frames of the first ``hook_seconds`` are embedded and
    averaged exactly like ``emb__image_hook`` for SnapUGC videos, so a model trained
    on one set of clips can be applied to the other. Writes ``out_path`` (.npz with
    ``ids`` = file names without extension, ``paths`` relative to ``videos_dir``,
    ``hook`` = (n, d) embeddings, ``n_frames``). Only embeddings are saved, never frames.
    """
    root = Path(videos_dir)
    found: list[Path] = []
    for dirpath, _, filenames in os.walk(root, followlinks=True):   # Kaggle mounts inputs as symlinks
        found += [Path(dirpath) / f for f in filenames if not f.startswith(".")]
    paths = sorted(p for p in found if p.suffix.lower() in VIDEO_SUFFIXES)
    if not paths:
        kinds = pd.Series([p.suffix.lower() or "(none)" for p in found]).value_counts().head(8).to_dict()
        hint = (" The clips look packed in an archive: unzip/untar it first and point --videos at the result."
                if any(k in kinds for k in (".zip", ".tar", ".gz", ".tgz")) else "")
        raise FileNotFoundError(f"No video files under {root}. Found {len(found)} files by type: {kinds}.{hint}")
    ids, rels, embs, counts = [], [], [], []
    t0 = time.time()
    frames_of = lambda p: video_frames(p, max_seconds=hook_seconds)  # noqa: E731
    with ThreadPoolExecutor(max_workers=workers or max(1, (os.cpu_count() or 2))) as pool:
        for i, (path, frames) in enumerate(zip(paths, pool.map(frames_of, paths)), 1):
            if len(frames):
                img = recognizer.embed_images(frames[:hook_seconds])
                ids.append(path.stem)
                rels.append(str(path.relative_to(root)))
                embs.append(img.mean(axis=0).astype(np.float32))
                counts.append(len(frames[:hook_seconds]))
            else:
                logger.warning("No frames decoded from %s", path)
            if i % 100 == 0 or i == len(paths):
                logger.info("Embedded %d/%d clips (%.0f s)", i, len(paths), time.time() - t0)
    np.savez_compressed(out_path, ids=np.array(ids), paths=np.array(rels), hook=np.stack(embs),
                        n_frames=np.array(counts))
    return pd.DataFrame({"id": ids, "path": rels, "n_frames": counts})


def recognition_feature_table(rec_dir: str | Path, ids: set[str] | None = None) -> pd.DataFrame:
    """One row per video: ``rec:<name>`` scalars and ``recemb:<kind>:<i>`` embeddings."""
    rows = []
    for path in sorted(Path(rec_dir).glob("*.npz")):
        if ids is not None and path.stem not in ids:
            continue
        try:
            with np.load(path) as d:
                row: dict[str, float | str] = {"video_id": path.stem}
                for k in d.files:
                    kind, name = k.split("__", 1)
                    if kind in ("lab", "ocr"):
                        row[f"rec:{name}"] = float(d[k])
                    elif kind == "emb":
                        row.update({f"recemb:{name}:{j}": float(x) for j, x in enumerate(d[k])})
        except Exception as exc:
            logger.warning("Unreadable recognition file %s: %s", path, exc)
            continue
        rows.append(row)
    if not rows:
        return pd.DataFrame(columns=["video_id"])
    return pd.DataFrame(rows).fillna(0.0)
