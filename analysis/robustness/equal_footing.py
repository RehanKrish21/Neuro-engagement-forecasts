"""Robustness check 4: are the feature-set comparisons fair?

As reported, the 98 brain features used a ridge with a moderate alpha grid while CLIP and AST
embeddings (1,000+ numbers) used one allowing much stronger shrinkage. Here every set is
re-scored (a) with the same ridge and the same wide alpha grid, tuned inside each training fold,
and (b) dimension-matched: each set compressed to 98 principal components (fitted inside each
training fold, so no test information leaks) before the same ridge.

    python analysis/robustness/equal_footing.py <run4_features.zip>
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

from fingerprint_check import load  # same data loading as check 1

from neuroengage.modeling import evaluate_video_model, pooled_metrics

HERE = Path(__file__).parent


def main() -> None:
    video, sets, _, _ = load(sys.argv[1])
    variants = {
        "as reported": {k: ("ridge_wide" if k in ("clip_image", "audio_ast") else "ridge") for k in sets},
        "same ridge, same alpha grid": {k: "ridge_full" for k in sets},
        "dimension-matched (98 PCs)": {k: ("pca98_ridge" if len(c) > 98 else "ridge_full") for k, c in sets.items()},
    }
    rows = []
    for name, models in variants.items():
        res = evaluate_video_model(video, "ecr", sets, group_col=None, seed=0, set_models=models)
        rows.append(pooled_metrics(res.oof_predictions, n_boot=1000).assign(variant=name))
    t = pd.concat(rows, ignore_index=True)
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    t.to_csv(out / "equal_footing.csv", index=False)
    piv = t.pivot(index="variant", columns="feature_set", values="spearman").loc[list(variants), list(sets)]
    print(f"{len(video)} videos. Pooled out-of-fold Spearman with ECR (dimensions: "
          + ", ".join(f"{k} {len(v)}" for k, v in sets.items()) + ")")
    print(piv.round(3).to_string())


if __name__ == "__main__":
    main()
