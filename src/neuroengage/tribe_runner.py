"""Thin wrapper around Meta's TRIBE v2 for batch feature extraction.

TRIBE v2 (``facebookresearch/tribev2``) is an optional dependency: it needs a
GPU, gated access to Llama 3.2-3B on Hugging Face, and is released under
CC BY-NC 4.0. Everything downstream of this module works on the cached
``.npz`` files it writes, so modeling can run on a laptop.
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .rois import (
    build_network_masks, load_hcp_vertex_labels, load_subcortical_masks, network_timeseries,
    subcortical_timeseries,
)

logger = logging.getLogger(__name__)

SUBCORTICAL_CHECKPOINT = "facebook/tribev2-subcortical"


@dataclass
class TribePrediction:
    """Predicted cortical response for one video.

    ``preds`` is ``(n_timesteps, n_vertices)``; ``times`` holds the start
    time in seconds of each row. TRIBE v2 already shifts predictions by 5 s
    to undo hemodynamic lag, so row ``t`` lines up with stimulus second ``t``.
    """

    video_id: str
    preds: np.ndarray
    times: np.ndarray
    duration: float | None = None  # stimulus length in seconds, if known
    raw: dict[str, np.ndarray] | None = None  # summaries of TRIBE's input features (see summarize_raw)
    precision: str | None = None  # "fp32" / "fp16"; None for files saved before this was recorded
    # (n_timesteps, n_voxels) from TRIBE v2's subcortical checkpoint, same rows as ``preds``; None if not run
    sub_preds: np.ndarray | None = None

    def trimmed(self) -> "TribePrediction":
        """Drop rows that start at or after the end of the stimulus.

        TRIBE predicts in fixed-length windows (100 s by default); with
        empty segments kept, the window's padding after the video ends comes
        back as extra rows that describe no stimulus at all.
        """
        if self.duration is None:
            return self
        keep = self.times < self.duration - 1e-6
        sub_preds = None if self.sub_preds is None else self.sub_preds[keep]
        return TribePrediction(self.video_id, self.preds[keep], self.times[keep], self.duration, self.raw,
                               self.precision, sub_preds)

    def save(self, path: str | Path) -> None:
        """Write atomically: a process killed mid-write never leaves a truncated ``.npz``."""
        path = Path(path)
        extra = {} if self.duration is None else {"duration": self.duration}
        if self.precision:
            extra["precision"] = self.precision
        if self.sub_preds is not None:
            extra["sub_preds"] = self.sub_preds
        extra.update({f"raw__{k}": v for k, v in (self.raw or {}).items()})
        tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        try:
            with open(tmp, "wb") as fh:
                np.savez_compressed(fh, video_id=self.video_id, preds=self.preds, times=self.times, **extra)
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)

    @classmethod
    def load(cls, path: str | Path, with_preds: bool = True, with_sub: bool = False) -> "TribePrediction":
        """``with_preds=False`` skips the (large) cortical array; ``with_sub`` also reads subcortical voxels."""
        with np.load(path, allow_pickle=False) as data:
            duration = float(data["duration"]) if "duration" in data.files else None
            raw = {k[5:]: data[k] for k in data.files if k.startswith("raw__")} or None
            precision = str(data["precision"]) if "precision" in data.files else None
            sub_preds = data["sub_preds"] if with_sub and "sub_preds" in data.files else None
            if with_preds or sub_preds is not None:
                times = data["times"]
                preds = data["preds"] if with_preds else np.zeros((len(times), 0), np.float32)
            else:
                preds, times = np.zeros((0, 0), np.float32), np.zeros(0)
            return cls(str(data["video_id"]), preds, times, duration, raw, precision, sub_preds).trimmed()


def try_load(path: str | Path, with_preds: bool = True, with_sub: bool = False) -> TribePrediction | None:
    """Load a prediction, or ``None`` (with a warning) if the file is unreadable."""
    try:
        return TribePrediction.load(path, with_preds=with_preds, with_sub=with_sub)
    except Exception as exc:  # truncated/corrupt file (e.g. a process killed mid-write)
        logger.warning("Unreadable prediction %s (%s): ignoring it", path, describe_exception(exc))
        return None


class TribeExtractor:
    """Runs TRIBE v2 over videos and caches predictions and network time series."""

    def __init__(
        self,
        checkpoint: str = "facebook/tribev2",
        cache_folder: str | Path = "./cache/tribe",
        device: str = "auto",
        low_memory: bool | None = None,
        precision: str = "fp32",
        num_workers: int | None = None,
        save_raw: bool = True,
        subcortical: str | None = None,
        subcortical_device: str = "cpu",
    ) -> None:
        """Load TRIBE v2.

        ``low_memory`` loads the Llama 3.2-3B text model in float16 straight onto
        the GPU (TRIBE's ``device="accelerate"`` mode, needs the ``accelerate``
        package) instead of float32 via CPU RAM: ~6.4 GB instead of ~13 GB, which
        is what lets it run on a free Colab T4 (15 GB GPU, ~12 GB RAM). Text
        features then differ slightly from TRIBE's float32 setup. ``None``
        enables it automatically on GPUs or machines with less than 30 GB.

        ``precision="fp16"`` runs feature extraction and TRIBE under CUDA
        autocast (float16). On T4-class GPUs this is much faster for the V-JEPA 2
        video model, which dominates run time, but features differ slightly from
        TRIBE's float32 setup and large models can overflow in float16: a video
        whose predictions come out non-finite fails instead of being saved. Use a
        separate ``cache_folder`` per precision, since TRIBE's feature cache does
        not record it. Check agreement with float32 on a few videos first.

        ``num_workers`` sets TRIBE's data-loader processes (default: up to 4).

        ``save_raw`` also stores summaries of TRIBE's own input features (see
        :func:`summarize_raw`) with each prediction, for the raw-feature
        baseline. It costs no extra GPU time.

        ``subcortical`` (e.g. ``"facebook/tribev2-subcortical"``, CC BY-NC 4.0)
        also predicts subcortical voxels (accumbens, caudate, putamen, amygdala,
        ...) with Meta's subcortical checkpoint. It reads the same input
        features as the cortical model, so no feature is computed twice; its
        small prediction network runs on ``subcortical_device`` (the CPU by
        default, about a second per video, so it takes no GPU memory). If it
        cannot be loaded, extraction continues with cortex only.
        """
        if precision not in ("fp32", "fp16"):
            raise ValueError("precision must be 'fp32' or 'fp16'")
        self.precision = precision
        self.save_raw = save_raw
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        try:
            from tribev2 import TribeModel
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ImportError(
                "TRIBE v2 is not installed. See the README section "
                "'Installing TRIBE v2'."
            ) from exc
        if low_memory is None:
            low_memory = needs_low_memory()
        self.low_memory = low_memory
        config_update: dict = {"data.num_workers": num_workers or min(4, os.cpu_count() or 1)}
        if low_memory:
            try:
                import accelerate  # noqa: F401
            except ImportError as exc:  # pragma: no cover - optional dependency
                raise ImportError(
                    "low_memory mode needs the 'accelerate' package: pip install accelerate"
                ) from exc
            config_update["data.text_feature.device"] = "accelerate"
            logger.info("TRIBE v2: low-memory mode (Llama 3.2 in float16 on GPU)")
        self.model = TribeModel.from_pretrained(
            checkpoint, cache_folder=str(cache_folder), device=device,
            config_update=config_update,
        )
        # Keep empty (silent/blank) seconds so rows stay on a regular grid.
        self.model.remove_empty_segments = False
        self._masks: dict[str, np.ndarray] | None = None
        self.sub_model = None
        self.sub_device = subcortical_device
        if subcortical:
            try:
                self.sub_model = load_subcortical_encoder(subcortical, self.model._model, subcortical_device)
                logger.info("Subcortical model loaded from %s (%d voxels, on %s)", subcortical,
                            self.sub_model.n_outputs, subcortical_device)
            except Exception as exc:  # the cortical run is worth more than a crash here
                logger.error("SUBCORTICAL MODEL NOT LOADED (%s): continuing with cortex only",
                             describe_exception(exc))

    @property
    def masks(self) -> dict[str, np.ndarray]:
        if self._masks is None:
            self._masks = build_network_masks(load_hcp_vertex_labels("fsaverage5"))
        return self._masks

    def predict(self, video_id: str, video_path: str | Path) -> TribePrediction:
        import contextlib

        precision = getattr(self, "precision", "fp32")
        autocast = contextlib.nullcontext()
        if precision == "fp16":
            import torch

            if torch.cuda.is_available():
                autocast = torch.autocast("cuda", dtype=torch.float16)
        # Record the per-modality features TRIBE feeds its brain-prediction layers
        # (V-JEPA 2 video, Wav2Vec-BERT audio, Llama 3.2 text) for the raw-feature baseline.
        captured: list = []
        sub_out: list[np.ndarray] = []
        sub_errors: list[BaseException] = []
        encoder = getattr(self.model, "_model", None)
        sub_model = getattr(self, "sub_model", None)
        save_raw = getattr(self, "save_raw", True)
        handle = None
        if (save_raw or sub_model is not None) and hasattr(encoder, "register_forward_pre_hook"):
            modalities = list(getattr(encoder, "feature_dims", {}) or {})

            def grab(module, args):
                batch = args[0]
                if save_raw:
                    data = {m: _to_numpy(batch.data[m]) for m in modalities if m in batch.data}
                    captured.append((data, list(getattr(batch, "segments", []))))
                if sub_model is not None and not sub_errors:
                    try:  # same inputs, second prediction network
                        sub_out.append(_subcortical_forward(sub_model, batch, getattr(self, "sub_device", "cpu")))
                    except Exception as exc:
                        sub_errors.append(exc)

            handle = encoder.register_forward_pre_hook(grab)
        try:
            with autocast:
                events = self.model.get_events_dataframe(video_path=str(video_path))
                preds, segments = self.model.predict(events=events, verbose=False)
        finally:
            if handle is not None:
                handle.remove()
        preds = np.asarray(preds, dtype=np.float32)
        if not np.isfinite(preds).all():
            raise FloatingPointError(
                f"non-finite predictions ({precision}); use precision='fp32' for this video"
            )
        sub_preds = None
        if sub_model is not None:
            if sub_errors:
                logger.warning("%s: subcortical prediction failed (%s); saving cortex only", video_id,
                               describe_exception(sub_errors[0]))
            elif sub_out:
                sub_preds = np.concatenate(sub_out).astype(np.float32)
                if len(sub_preds) != len(preds) or not np.isfinite(sub_preds).all():
                    logger.warning("%s: subcortical prediction unusable (%d rows vs %d, finite: %s); "
                                   "saving cortex only", video_id, len(sub_preds), len(preds),
                                   bool(np.isfinite(sub_preds).all()))
                    sub_preds = None
        times = np.array([float(s.start) for s in segments])
        order = np.argsort(times)
        t0 = times.min()
        duration = stimulus_duration(events, t0)
        raw = summarize_raw(captured, t0, duration) if captured else None
        # e.g. "fp32+text_fp16": autocast precision, plus Llama loaded in float16 in low-memory mode
        tag = precision + ("+text_fp16" if getattr(self, "low_memory", False) else "")
        pred = TribePrediction(video_id, preds[order], times[order] - t0, duration, raw, tag,
                               None if sub_preds is None else sub_preds[order])
        return pred.trimmed()

    def run(
        self,
        manifest: pd.DataFrame,
        out_dir: str | Path,
        overwrite: bool = False,
        skip_errors: bool = True,
        table_name: str = "network_timeseries",
        deadline: float | None = None,
    ) -> pd.DataFrame:
        """Extract every video in ``manifest`` (columns ``video_id``, ``path``).

        Re-running resumes: videos with a cached ``.npz`` are not recomputed.
        Videos that fail are logged to ``failures.csv`` and skipped. With a
        ``deadline`` (``time.time()`` value), no new video is started after it;
        already-cached videos are still included.

        Writes ``<out_dir>/preds/<video_id>.npz`` (full vertex predictions) and
        returns the long-format network time series, also saved as
        ``<out_dir>/network_timeseries.parquet`` (or ``.csv`` without pyarrow).
        """
        out_dir = Path(out_dir)
        (out_dir / "preds").mkdir(parents=True, exist_ok=True)
        frames, failures = [], []
        last_exc: Exception | None = None
        total = len(manifest)
        deferred = 0
        for i, row in enumerate(manifest.itertuples(index=False), 1):
            vid = str(row.video_id)
            cache = out_dir / "preds" / f"{vid}.npz"
            try:
                pred = try_load(cache) if cache.exists() and not overwrite else None
                if pred is not None:
                    pass  # already done (an unreadable file is recomputed below)
                elif deadline is not None and time.time() > deadline:
                    deferred += 1
                    continue
                else:
                    logger.info("TRIBE v2 [%d/%d]: %s", i, total, vid)
                    pred = self.predict(vid, row.path)
                    pred.save(cache)
            except Exception as exc:  # corrupt/silent/too-short videos
                if not skip_errors:
                    raise
                chain = describe_exception(exc)
                logger.warning("Skipping %s: %s", vid, chain)
                failures.append({"video_id": vid, "error": chain})
                last_exc = exc
                continue
            frames.append(to_long(pred, self.masks))
        if deferred:
            logger.warning("Time budget reached: %d videos not started (re-run to continue)", deferred)
        if failures:
            name = "failures.csv" if table_name == "network_timeseries" else f"failures_{table_name}.csv"
            pd.DataFrame(failures).to_csv(out_dir / name, index=False)
        if not frames:
            # Chain the last error so the notebook shows the original traceback.
            raise RuntimeError(
                f"TRIBE v2 failed on every video. Last error: "
                f"{failures[-1]['error'] if failures else 'unknown'}"
            ) from last_exc
        long = pd.concat(frames, ignore_index=True)
        save_table(long, out_dir / table_name)
        return long


HOOK_SECONDS_RAW = 5.0


def load_subcortical_encoder(checkpoint: str | Path, cortical_encoder, device: str = "cpu"):
    """TRIBE v2's subcortical prediction network, built like the loaded cortical one.

    ``checkpoint`` is a Hugging Face repo id or a folder holding ``best.ckpt``.
    The released subcortical checkpoint has the cortical model's architecture
    with a different output layer (8,808 subcortical voxels), but it stores no
    build arguments, so ``TribeModel.from_pretrained`` cannot load it. The
    network is built here from the cortical model's own configuration, and
    every weight must match (``strict=True``).
    """
    import torch

    path = Path(checkpoint)
    if path.is_dir():
        ckpt_path = path / "best.ckpt"
    elif path.is_file():
        ckpt_path = path
    else:
        from huggingface_hub import hf_hub_download

        ckpt_path = hf_hub_download(str(checkpoint), "best.ckpt")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True, mmap=True)
    state = {k.removeprefix("model."): v for k, v in ckpt["state_dict"].items()}
    del ckpt
    model = cortical_encoder.config.build(
        feature_dims=cortical_encoder.feature_dims,
        n_outputs=int(state["predictor.weights"].shape[-1]),
        n_output_timesteps=cortical_encoder.n_output_timesteps,
    )
    model.load_state_dict(state, strict=True, assign=True)
    model.to(device)
    model.eval()
    return model


class _BatchView:
    """The part of a TRIBE batch its prediction network reads: ``.data``."""

    def __init__(self, data: dict) -> None:
        self.data = data


def _subcortical_forward(sub_model, batch, device: str = "cpu") -> np.ndarray:
    """Run the subcortical network on a cortical batch; returns ``(batch * time, voxels)``.

    Rows are ordered like ``TribeModel.predict`` orders the cortical ones
    (``"b d t -> (b t) d"``). The batch's tensors are copied to ``device``.
    """
    data = {k: (v.detach().to(device) if hasattr(v, "detach") else v) for k, v in batch.data.items()}
    y = _to_numpy(sub_model(_BatchView(data)))  # batch, voxels, time
    return np.transpose(y, (0, 2, 1)).reshape(-1, y.shape[1])


def _to_numpy(x) -> np.ndarray:
    if hasattr(x, "detach"):
        return x.detach().float().cpu().numpy()
    return np.asarray(x, dtype=np.float32)


def summarize_raw(
    captured: list, t0: float, duration: float | None, hook_seconds: float = HOOK_SECONDS_RAW
) -> dict[str, np.ndarray]:
    """Summarise TRIBE's per-modality input features for one video.

    ``captured`` holds ``(data, segments)`` per forward pass, where
    ``data[modality]`` is ``(batch, layer_groups, features, time)`` (or without
    the layer axis) and each segment has ``start`` and ``duration``. Samples at
    or after the end of the stimulus (window padding) are dropped. Returns, per
    modality: ``<m>__mean`` (average over the video) and ``<m>__hook`` (average
    over the first ``hook_seconds``), each flattened over layer groups, plus
    ``<m>__present`` (1.0).
    """
    per_mod: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
    for data, segments in captured:
        for m, arr in data.items():
            arr = np.asarray(arr, dtype=np.float32)
            if arr.ndim == 3:
                arr = arr[:, None]
            for b in range(arr.shape[0]):
                x = arr[b]  # L, H, T
                n_t = x.shape[-1]
                seg = segments[b] if b < len(segments) else None
                start = float(getattr(seg, "start", t0)) - t0 if seg is not None else 0.0
                seg_dur = float(getattr(seg, "duration", n_t)) if seg is not None else float(n_t)
                times = start + np.arange(n_t) * seg_dur / n_t
                keep = times < duration - 1e-6 if duration is not None else np.ones(n_t, bool)
                if keep.any():
                    per_mod.setdefault(m, []).append((x[..., keep], times[keep]))
    out: dict[str, np.ndarray] = {}
    for m, parts in per_mod.items():
        x = np.concatenate([p[0] for p in parts], axis=-1)
        t = np.concatenate([p[1] for p in parts])
        hook = t < hook_seconds
        if not hook.any():
            hook = t <= t.min()
        out[f"{m}__mean"] = x.mean(axis=-1).ravel().astype(np.float32)
        out[f"{m}__hook"] = x[..., hook].mean(axis=-1).ravel().astype(np.float32)
        out[f"{m}__present"] = np.array([1.0], np.float32)
    return out


def raw_feature_table(preds_dir: str | Path, ids: set[str] | None = None) -> pd.DataFrame:
    """One row per video with saved raw-feature summaries; columns ``raw:<m>:<stat>:<i>``.

    A modality missing for a video (e.g. text when nobody speaks) is filled
    with zeros, as TRIBE itself does, with ``raw:<m>:present = 0``. Videos
    predicted before raw features were saved are skipped.
    """
    rows: dict[str, dict[str, np.ndarray]] = {}
    for path in sorted(Path(preds_dir).glob("*.npz")):
        if ids is not None and path.stem not in ids:
            continue
        pred = try_load(path, with_preds=False)
        if pred is not None and pred.raw:
            rows[path.stem] = pred.raw
    if not rows:
        return pd.DataFrame(columns=["video_id"])
    dims: dict[str, int] = {}
    for raw in rows.values():
        for k, v in raw.items():
            dims[k] = max(dims.get(k, 0), v.size)
    modalities = sorted({k.split("__")[0] for k in dims})
    blocks, names = [], []
    for m in modalities:
        for stat in ("mean", "hook"):
            key = f"{m}__{stat}"
            if key not in dims:
                continue
            mat = np.zeros((len(rows), dims[key]), np.float32)
            for i, raw in enumerate(rows.values()):
                if key in raw:
                    mat[i, : raw[key].size] = raw[key]
            blocks.append(mat)
            names += [f"raw:{m}:{stat}:{j}" for j in range(dims[key])]
        present = np.array([[float(f"{m}__present" in raw)] for raw in rows.values()], np.float32)
        blocks.append(present)
        names.append(f"raw:{m}:present")
    table = pd.DataFrame(np.hstack(blocks), columns=names)
    table.insert(0, "video_id", list(rows))
    return table


def stimulus_duration(events: pd.DataFrame, t0: float = 0.0) -> float | None:
    """End of the last event (video/audio/word) relative to ``t0``, in seconds."""
    if not {"start", "duration"} <= set(events.columns):
        return None
    end = pd.to_numeric(events["start"], errors="coerce") + pd.to_numeric(
        events["duration"], errors="coerce"
    )
    end = end.max()
    return None if pd.isna(end) else float(end) - t0


def needs_low_memory(threshold_gb: float = 30.0) -> bool:
    """True when the GPU or system RAM is too small for TRIBE's float32 Llama."""
    try:
        ram_gb = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9
    except (ValueError, OSError, AttributeError):
        ram_gb = float("inf")
    gpu_gb = float("inf")
    try:
        import torch

        if torch.cuda.is_available():
            gpu_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    except Exception:  # pragma: no cover - torch missing or broken
        pass
    return min(ram_gb, gpu_gb) < threshold_gb


def describe_exception(exc: BaseException) -> str:
    """``Outer -> ... -> root cause`` for wrapped errors.

    TRIBE's feature extractors re-raise loading failures as a generic
    "Model loading went wrong"; the useful message is the root cause.
    """
    parts, seen = [], set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        parts.append(f"{type(cur).__name__}: {cur}".strip())
        cur = cur.__cause__ or cur.__context__
    return " -> ".join(parts)


def to_long(pred: TribePrediction, masks: dict[str, np.ndarray]) -> pd.DataFrame:
    """Network time series for one prediction, with ``video_id`` and ``t`` columns."""
    ts = network_timeseries(pred.preds, masks)
    ts.insert(0, "t", pred.times)
    ts.insert(0, "video_id", pred.video_id)
    return ts


def save_table(df: pd.DataFrame, stem: str | Path) -> Path:
    stem = Path(stem)
    try:
        path = stem.with_suffix(".parquet")
        df.to_parquet(path, index=False)
    except ImportError:
        path = stem.with_suffix(".csv")
        df.to_csv(path, index=False)
    return path


def load_table(stem: str | Path) -> pd.DataFrame:
    stem = Path(stem)
    if stem.suffix in {".parquet", ".csv"}:
        candidates = [stem]
    else:
        candidates = [stem.with_suffix(".parquet"), stem.with_suffix(".csv")]
    for path in candidates:
        if path.exists():
            if path.suffix == ".parquet":
                return pd.read_parquet(path)
            return pd.read_csv(path, dtype={"video_id": str})
    raise FileNotFoundError(f"No table at {stem} (.parquet or .csv)")


def timeseries_from_preds(
    preds_dir: str | Path,
    ids: set[str] | None = None,
    masks: dict[str, np.ndarray] | None = None,
) -> pd.DataFrame:
    """Network time series rebuilt straight from saved ``.npz`` predictions.

    Used when a shard's table is missing (e.g. one GPU process died), so every
    finished video is analysed, not only those in surviving shard tables.
    """
    if masks is None:
        masks = build_network_masks(load_hcp_vertex_labels("fsaverage5"))
    frames = []
    for path in sorted(Path(preds_dir).glob("*.npz")):
        if ids is not None and path.stem not in ids:
            continue
        pred = try_load(path)
        if pred is not None and len(pred.times):
            frames.append(to_long(pred, masks))
    if not frames:
        raise FileNotFoundError(f"No readable predictions in {preds_dir}")
    return pd.concat(frames, ignore_index=True)


def subcortical_from_preds(preds_dir: str | Path, ids: set[str] | None = None) -> pd.DataFrame:
    """Long table ``video_id, t, sub_<region>...`` from saved predictions that include subcortex.

    Videos predicted without the subcortical checkpoint are skipped; the
    result is empty (columns only) if none has it.
    """
    masks = load_subcortical_masks()
    frames = []
    for path in sorted(Path(preds_dir).glob("*.npz")):
        if ids is not None and path.stem not in ids:
            continue
        pred = try_load(path, with_preds=False, with_sub=True)
        if pred is None or pred.sub_preds is None or not len(pred.times):
            continue
        ts = subcortical_timeseries(pred.sub_preds, masks)
        ts.insert(0, "t", pred.times)
        ts.insert(0, "video_id", pred.video_id)
        frames.append(ts)
    if not frames:
        return pd.DataFrame(columns=["video_id", "t"])
    return pd.concat(frames, ignore_index=True)


def prediction_info(preds_dir: str | Path, ids: set[str] | None = None) -> pd.DataFrame:
    """``video_id, precision`` per saved prediction (``unknown`` before v0.11)."""
    rows = []
    for path in sorted(Path(preds_dir).glob("*.npz")):
        if ids is not None and path.stem not in ids:
            continue
        pred = try_load(path, with_preds=False)
        if pred is not None:
            rows.append({"video_id": path.stem, "precision": pred.precision or "unknown"})
    return pd.DataFrame(rows, columns=["video_id", "precision"])


def merge_shards(out_dir: str | Path, pattern: str = "network_timeseries_shard*") -> Path:
    """Concatenate per-shard time series tables into ``network_timeseries``."""
    out_dir = Path(out_dir)
    paths = sorted(p for p in out_dir.glob(pattern) if p.suffix in {".parquet", ".csv"})
    if not paths:
        raise FileNotFoundError(f"No {pattern} tables in {out_dir}")
    frames = [load_table(p) for p in paths]
    merged = pd.concat(frames, ignore_index=True).drop_duplicates(["video_id", "t"])
    return save_table(merged, out_dir / "network_timeseries")
