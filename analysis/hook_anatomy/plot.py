"""Figures for the hook anatomy analysis (reads results/*.csv written by hook_anatomy.py)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

HERE = Path(__file__).parent
TEXT, TEXT2, GRID = "#191919", "#666666", "#e5e5e5"
GROUP_COLORS = {"shown": "#257de0", "text on screen": "#f47230", "sound": "#00b894", "metadata": "#8c8c8c"}
GROUP_LABELS = {"shown": "What's shown (CLIP)", "text on screen": "Text on screen (OCR)",
                "sound": "Sound (AudioSet / signal)", "metadata": "Metadata"}
SIGNAL_NAMES = {
    "audio: speech": "Speech (audio)", "audio: music": "Music (audio)",
    "language": "Language network", "ventral_attention": "Ventral attention", "auditory": "Auditory cortex",
    "global": "Whole cortex", "face_body": "Face & body areas", "dorsal_attention": "Dorsal attention",
    "visual_motion": "Visual motion", "default_mode": "Default mode", "visual_early": "Early visual",
    "pattern_shift": "Pattern shift", "salience_insula": "Salience (insula)", "valuation_mpfc": "Valuation (mPFC)",
}


def style(ax) -> None:
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=TEXT2, length=0)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def forest() -> None:
    t = pd.read_csv(HERE / "results" / "what_hooks_people.csv")
    t = t[t["q_bh"] < 0.05].sort_values("rho").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(10, 0.36 * len(t) + 1.6), dpi=200)
    style(ax)
    y = np.arange(len(t))
    ax.axvline(0, color=TEXT2, linewidth=1)
    for g, color in GROUP_COLORS.items():
        m = t["group"] == g
        ax.hlines(y[m], t.loc[m, "rho_lo"], t.loc[m, "rho_hi"], color=color, linewidth=2, alpha=0.55)
        ax.scatter(t.loc[m, "rho"], y[m], s=46, color=color, edgecolor="white", linewidth=1.5, zorder=3,
                   label=GROUP_LABELS[g])
    ax.set_yticks(y, [f[0].upper() + f[1:] for f in t["feature"]], color=TEXT, fontsize=9)
    xmax = t["rho_hi"].max() + 0.12
    ax.set_xlim(t["rho_lo"].min() - 0.03, xmax)
    ax.set_ylim(-0.6, len(t) - 0.1)
    for yi, pp in zip(y, t["top_vs_bottom_pp"]):
        ax.text(xmax - 0.005, yi, f"{pp:+.0f} pts", va="center", ha="right", fontsize=8.5, color=TEXT2)
    ax.text(xmax - 0.005, len(t) - 0.55, "top vs bottom", va="bottom", ha="right", fontsize=8, color=TEXT2)
    ax.set_xlabel("Rank correlation with the share of viewers who stay past 5 s (95% CI)", color=TEXT2, fontsize=9)
    ax.set_title("What goes with a better hook: 1,340 Snapchat videos", loc="left", color=TEXT, fontsize=12,
                 fontweight="bold", pad=26)
    ax.text(0, 1.01, "Features of the first 5 seconds; only those with false-discovery-adjusted q < 0.05. "
            "\"pts\" = difference in % of viewers staying.", transform=ax.transAxes, fontsize=8.5, color=TEXT2)
    ax.legend(loc="lower right", bbox_to_anchor=(0.86, 0.0), frameon=False, fontsize=8.5, labelcolor=TEXT)
    fig.tight_layout()
    fig.savefig(HERE / "what_hooks_people.png", facecolor="white")
    plt.close(fig)


def heatmap() -> None:
    p = pd.read_csv(HERE / "results" / "per_second.csv")
    wide = p.pivot(index="signal", columns="second", values="rho_controlling_length")
    order = wide.mean(axis=1).sort_values(ascending=False).index
    wide = wide.loc[order]
    cmap = LinearSegmentedColormap.from_list("div", ["#c42e30", "#ec4647", "#efefef", "#257de0", "#1757ac"])
    lim = 0.22
    fig, ax = plt.subplots(figsize=(7.2, 6.2), dpi=200)
    im = ax.imshow(wide.to_numpy(float), cmap=cmap, vmin=-lim, vmax=lim, aspect="auto")
    for i in range(wide.shape[0]):
        for j in range(wide.shape[1]):
            v = wide.iat[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=8,
                        color="white" if abs(v) > 0.15 else TEXT)
            else:
                ax.text(j, i, "–", ha="center", va="center", fontsize=8, color=TEXT2)
    ax.set_xticks(range(wide.shape[1]), [f"{s}–{s + 1} s" for s in wide.columns], color=TEXT2, fontsize=8.5)
    ax.set_yticks(range(wide.shape[0]), [SIGNAL_NAMES.get(s, s) for s in wide.index], color=TEXT, fontsize=9)
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_xticks(np.arange(-0.5, wide.shape[1]), minor=True)
    ax.set_yticks(np.arange(-0.5, wide.shape[0]), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", length=0)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.outline.set_visible(False)
    cb.ax.tick_params(colors=TEXT2, labelsize=8, length=0)
    cb.set_label("Rank correlation with hook (controlling for length)", color=TEXT2, fontsize=8.5)
    ax.set_title("Second by second: which moments of the opening matter?", loc="left", color=TEXT,
                 fontsize=12, fontweight="bold", pad=24)
    ax.text(0, 1.01, "TRIBE's predicted response per brain network, plus speech and music (audio). "
            "Blue = more viewers stay.", transform=ax.transAxes, fontsize=8, color=TEXT2)
    fig.tight_layout()
    fig.savefig(HERE / "per_second.png", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    forest()
    heatmap()
    print("wrote", HERE / "what_hooks_people.png", HERE / "per_second.png")
