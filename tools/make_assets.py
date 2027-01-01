"""Charts of the README from results.json: python tools/make_assets.py"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE / "style")]

from wykres import GOLD, GRAY, GREEN, NAVY, RED, TEAL, okno, plt  # noqa: E402

ASSETS = HERE.parent / "docs" / "assets"
R = json.loads((HERE.parent / "results.json").read_text())


def error() -> None:
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.4, 3.9), width_ratios=[1.5, 1])
    for box, color, mark in ((0.0, TEAL, "o"), (2.0, NAVY, "s"), (4.0, RED, "^")):
        rows = [r for r in R["angle"] if r["box_px"] == box]
        x = [r["angle_deg"] for r in rows]
        a.plot(x, [r["p95_cm"] for r in rows], color=color, marker=mark, ms=5)
        a.plot(x, [r["median_cm"] for r in rows], color=color, ls="--", lw=1.2, marker=mark, ms=3)
        a.annotate(
            f"boxes {box:.0f} px off",
            (x[-1], rows[-1]["p95_cm"]),
            (6, 0),
            textcoords="offset points",
            color=color,
            va="center",
        )
    a.plot([], [], color=GRAY, label="95 % of the situations are below")
    a.plot([], [], color=GRAY, ls="--", lw=1.2, label="median")
    a.legend(loc="upper center", fontsize=9)
    a.set(
        title="Error of the lead by the angle of the camera",
        xlabel="degrees between the view and the offside line",
        ylabel="cm",
    )
    a.set_xlim(-54, 80)
    a.set_xticks(range(-50, 51, 10))
    a.set_ylim(0)
    x = [r["pixels_per_metre"] for r in R["zoom"]]
    b.plot(x, [r["p95_cm"] for r in R["zoom"]], color=NAVY, marker="s", ms=5)
    b.plot(x, [r["median_cm"] for r in R["zoom"]], color=NAVY, ls="--", lw=1.2, marker="s", ms=3)
    b.set(title="and by the size of the players", xlabel="pixels per metre", ylabel="cm")
    b.set_ylim(0)
    n = R["angle"][0]["n"]
    okno(
        fig,
        ASSETS / "error.png",
        "error.csv",
        "chart",
        status=[f"{n} situations per point", "1920 x 1080, clicks 1.5 px off"],
    )


def decisions() -> None:
    d = R["decisions"]
    rows = d["by_margin_cm"]
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.7), sharey=True)
    for ax, pre, title in ((axes[0], "first_", "First version, June 2026"), (axes[1], "", "This version")):
        low = [0.0] * len(rows)
        for key, color, name in (("right", GREEN, "right"), ("open", GOLD, "left open"), ("wrong", RED, "wrong")):
            v = [100 * r[pre + key] for r in rows]
            ax.bar([r["from"] + 5 for r in rows], v, 9, bottom=low, color=color, label=name)
            low = [p + q for p, q in zip(low, v, strict=True)]
        ax.set(title=title, xlabel="true distance from the offside line, cm")
        ax.grid(False)
        ax.set_xticks(range(0, 151, 30))
    axes[0].set_ylabel("% of the decisions")
    axes[0].legend(loc="lower right", fontsize=9)
    w = 100 * d["first_version"]["wrong"], 100 * d["this_version"]["wrong"]
    okno(
        fig,
        ASSETS / "decisions.png",
        "decisions.csv",
        "chart",
        status=[f"{d['situations']} situations, the same boxes", f"wrong: {w[0]:.1f} % then, {w[1]:.2f} % now"],
    )


if __name__ == "__main__":
    error()
    decisions()
