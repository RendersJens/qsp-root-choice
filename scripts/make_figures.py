"""Figures 1 and 2 and the rows of Table 2, from the results of the run scripts.

    python scripts/make_figures.py

reads results/table2_catalogues.json and results/figure2_copies.json and writes

* figures/catalogue.pdf (Figure 1): summed phase of every root choice of the
  degree-21 1/(kappa x) target;
* figures/channel_copies.pdf (Figure 2): copies for output trace distance 1e-3
  against degree, one panel per family;
* tables/table2_rows.tex (Table 2): one row per family and a row of medians.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from rootchoice.search import expected_best_of

ROOT = Path(__file__).resolve().parents[1]
RANDOM_K = 8
FIGURE1_TARGET = ("inverse", 21)

INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"
# Three categorical colours that stay distinguishable for all pairs, and a dark
# dashed reference for the phase-optimal root choice; every series also has a marker.
SERIES = {"canonical": ("#257de0", "o", "canonical (pyqsp, PennyLane)", "-"),
          "alternation": ("#f47230", "s", "alternation by |r|", "-"),
          "random8": ("#00b894", "v", "best of 8 random", "-"),
          "phase_optimal": (INK, "^", "phase-optimal root choice", "--")}
FAMILY_LABEL = {"threshold": "threshold erf(βx)", "amplification": "linear amplification",
                "sin": "sin(τx)", "inverse": "1/(κx)", "arcsin": "arcsin x", "power": "$x^d$"}
FAMILY_TEX = {"threshold": "threshold", "amplification": "amplification", "sin": "$\\sin(\\tau x)$",
              "inverse": "$1/(\\kappa x)$", "arcsin": "$\\arcsin x$", "power": "$x^d$"}

plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 7.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.edgecolor": INK_2,
    "axes.labelcolor": INK, "xtick.color": INK_2, "ytick.color": INK_2,
    "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.6, "pdf.fonttype": 42,
})


def load(name: str) -> list[dict]:
    return json.loads((ROOT / "results" / name).read_text())["targets"]


def figure1(rows: list[dict]) -> None:
    family, degree = FIGURE1_TARGET
    row = next(r for r in rows if r["family"] == family and r["degree"] == degree)
    costs = np.array(row["costs"], float)
    marks = [("phase-optimal", row["optimum"], SERIES["phase_optimal"][0], SERIES["phase_optimal"][3]),
             (f"best of {RANDOM_K} random (expected)", expected_best_of(costs, RANDOM_K),
              SERIES["random8"][0], "-"),
             ("alternation", row["alternation"]["cost"], SERIES["alternation"][0], "-"),
             ("canonical", row["canonical"]["cost"], SERIES["canonical"][0], "-")]
    top = 1.04 * row["canonical"]["cost"]
    fig, ax = plt.subplots(figsize=(6.5, 2.4))
    ax.hist(costs, bins=np.linspace(0, top, 61), color="#b9cde6", edgecolor="white", linewidth=0.6)
    for label, value, color, style in marks:
        ax.axvline(value, color=color, linestyle=style, linewidth=1.4, label=f"{label}: {value:.2f}")
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[::-1], labels[::-1], loc="center left", bbox_to_anchor=(1.01, 0.5),
              frameon=False, handlelength=1.8)
    ax.set_xlabel("summed phase $C=\\sum|\\phi_k|$ (rad)")
    ax.set_ylabel("root choices")
    ax.set_xlim(0, top)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.set_title(f"all {len(costs)} root choices of the degree-{degree} {FAMILY_LABEL[family]} target",
                 loc="left", color=INK)
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "catalogue.pdf")
    plt.close(fig)


def table2(rows: list[dict]) -> None:
    """One row per family: degrees, how often canonical is the worst root choice, the
    canonical excess over the phase-optimal root choice, the share of that excess
    removed by alternation and by the best of 8 random root choices (exact
    expectation), and the copy saving (C_can / C_opt)^2 predicted by eq. (6)."""
    span = lambda values, fmt: f"{fmt(min(values))}--{fmt(max(values))}"
    percent = lambda x: f"{100 * x:.0f}"
    pooled = {"excess": [], "alternation": [], "random": [], "copies": []}
    worst_total, lines = 0, []
    for family, label in FAMILY_TEX.items():
        selected = sorted((r for r in rows if r["family"] == family and "costs" in r),
                          key=lambda r: r["degree"])
        values = {key: [] for key in pooled}
        worst = sum(r["canonical"]["rank_from_worst"] == 1 for r in selected)
        for r in selected:
            canonical, optimum = r["canonical"]["cost"], r["optimum"]
            removed = lambda cost: (canonical - cost) / (canonical - optimum)
            values["excess"].append(canonical / optimum - 1)
            values["copies"].append((canonical / optimum) ** 2)
            if r["alternation"]:
                values["alternation"].append(removed(r["alternation"]["cost"]))
            values["random"].append(removed(expected_best_of(np.array(r["costs"], float), RANDOM_K)))
        for key in pooled:
            pooled[key] += values[key]
        worst_total += worst
        lines.append(f"{label} & {selected[0]['degree']}--{selected[-1]['degree']} & {worst}/{len(selected)} & "
                     f"{span(values['excess'], percent)}\\% & {span(values['alternation'], percent)}\\% & "
                     f"{span(values['random'], percent)}\\% & "
                     f"{span(values['copies'], lambda x: f'{x:.1f}')}$\\times$ \\\\")
    median = lambda key: float(np.median(pooled[key]))
    degrees = [r["degree"] for r in rows]
    lines += ["\\midrule",
              f"all, median & {min(degrees)}--{max(degrees)} & {worst_total}/{len(pooled['excess'])} & "
              f"{percent(median('excess'))}\\% & {percent(median('alternation'))}\\% & "
              f"{percent(median('random'))}\\% & {median('copies'):.1f}$\\times$ \\\\"]
    (ROOT / "tables" / "table2_rows.tex").write_text("\n".join(lines) + "\n\\bottomrule\n")


def figure2(rows: list[dict]) -> None:
    families = [f for f in FAMILY_LABEL if any(r["family"] == f and r["sets"] for r in rows)]
    fig, axes = plt.subplots(2, 3, figsize=(6.5, 3.9), sharex=True)
    # x^d needs orders of magnitude more copies (tiny success probability), so it gets its own
    # vertical scale, with tick labels on the right. The other panels share one scale.
    shared = [ax for ax, family in zip(axes.flat, families) if family != "power"]
    for ax in shared[1:]:
        ax.sharey(shared[0])
    for ax, family in zip(axes.flat, families):
        selected = sorted((r for r in rows if r["family"] == family), key=lambda r: r["degree"])
        for key, (color, marker, label, style) in SERIES.items():
            points = [(r["degree"], r["sets"][key]["median_copies"]) for r in selected
                      if r["sets"].get(key) and r["sets"][key]["median_copies"]]
            ax.plot(*zip(*points), color=color, marker=marker, markersize=4, linewidth=1.4,
                    linestyle=style, label=label, markeredgecolor="white", markeredgewidth=0.6)
        ax.set_yscale("log")
        ax.set_xscale("log")
        ax.set_title(FAMILY_LABEL[family], loc="left", color=INK)
        ax.grid(color=GRID, linewidth=0.6, which="major")
        ax.set_axisbelow(True)
    for ax in axes.flat[len(families):]:
        ax.set_visible(False)
    ticks = [9, 13, 17, 25, 41, 81]
    for ax in axes[-1]:
        ax.set_xticks(ticks)
        ax.set_xticklabels([str(t) for t in ticks])
        ax.minorticks_off()
        ax.set_xlabel("degree $d$")
    for ax in axes[:, 0]:
        ax.set_ylabel("copies, trace dist. $10^{-3}$")
    for ax in shared:
        if ax not in axes[:, 0]:
            ax.tick_params(labelleft=False)
    for ax, family in zip(axes.flat, families):
        if family == "power":
            ax.tick_params(left=False, labelleft=False, right=True, labelright=True)
            ax.spines["right"].set_visible(True)
            ax.set_title(FAMILY_LABEL[family] + " (own scale)", loc="left", color=INK)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(ROOT / "figures" / "channel_copies.pdf")
    plt.close(fig)


def main() -> None:
    (ROOT / "figures").mkdir(exist_ok=True)
    (ROOT / "tables").mkdir(exist_ok=True)
    catalogues = load("table2_catalogues.json")
    figure1(catalogues)
    table2(catalogues)
    figure2(load("figure2_copies.json"))
    print(f"wrote {ROOT / 'figures'} and {ROOT / 'tables'}")


if __name__ == "__main__":
    main()
