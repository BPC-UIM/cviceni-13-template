# -*- coding: utf-8 -*-
"""Autorsky skript: generuje obrazky do docs/img/ pro README (NENI studentsky ukol).

Spousteni z korene repozitare:  python docs/code/gen_figures.py

Skript je zamerne nezavisly na src/ (studentske stuby): hustoty pocita primo
v NumPy / scipy, kosatce nacita ze sklearn. Obrazky se verzuji (docs/img/
neni v .gitignore).

Obrazky:
  bayes_1d_prior.png       -- Bayesovo pravidlo v 1D a posun hranice priorem
  naivni_vs_plna_kov.png   -- elipsa naivniho Bayese vs. plna kovariance (versicolor)
  base_rate_screening.png  -- 1000 pacientu: prevalence 1 %, Se 90 %, Sp 95 %
"""

from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Ellipse  # noqa: E402
from scipy.stats import norm  # noqa: E402
from sklearn.datasets import load_iris  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "img")

# Stejne barvy trid jako dataio/plotting.py (trida 0 modra, 1 oranzova, 2 zelenomodra).
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TEXT, MUTED, GRID, SURFACE = "#191919", "#666666", "#e5e5e5", "#ffffff"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "axes.edgecolor": MUTED, "axes.labelcolor": TEXT, "axes.titlecolor": TEXT,
    "xtick.color": MUTED, "ytick.color": MUTED, "font.size": 10,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
})


def _save(fig: plt.Figure, name: str) -> None:
    """Ulozi obrazek do docs/img/ a zavre ho."""
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, name)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"ulozeno: {os.path.normpath(path)}")


# --------------------------------------------------------------------------- #
#  1) Bayesovo pravidlo v 1D a vliv prioru                                    #
# --------------------------------------------------------------------------- #
def bayes_1d_prior() -> None:
    """Horni radek P(c) p(x|c), dolni P(c|x); sloupce = vyvazene vs. nevyvazene priory."""
    mu_a, mu_b, sd = 2.0, 5.0, 1.0
    x = np.linspace(-1.0, 8.0, 900)
    pdf_a, pdf_b = norm.pdf(x, mu_a, sd), norm.pdf(x, mu_b, sd)

    fig, axes = plt.subplots(2, 2, figsize=(11, 6.2), sharex=True,
                             gridspec_kw={"height_ratios": [1.15, 1]})
    for col, (p_a, p_b) in enumerate(((0.5, 0.5), (0.8, 0.2))):
        joint_a, joint_b = p_a * pdf_a, p_b * pdf_b
        post_a = joint_a / (joint_a + joint_b)
        # hranice: P(A) p(x|A) = P(B) p(x|B); pri stejnem sd primka v 1D = bod
        boundary = (mu_a + mu_b) / 2 + sd ** 2 * np.log(p_a / p_b) / (mu_b - mu_a)

        top, bottom = axes[0, col], axes[1, col]
        for ax in (top, bottom):
            ax.axvspan(x[0], boundary, color=BLUE, alpha=0.06, linewidth=0)
            ax.axvspan(boundary, x[-1], color=ORANGE, alpha=0.06, linewidth=0)
            ax.axvline(boundary, color=TEXT, linewidth=1.2)
        top.plot(x, joint_a, color=BLUE, linewidth=2, label="A: P(A) p(x | A)")
        top.plot(x, joint_b, color=ORANGE, linewidth=2, label="B: P(B) p(x | B)")
        top.plot(x, pdf_a, color=BLUE, linewidth=1, linestyle=":", label="p(x | A)")
        top.plot(x, pdf_b, color=ORANGE, linewidth=1, linestyle=":", label="p(x | B)")
        top.set_title(f"P(A) = {p_a:.1f},  P(B) = {p_b:.1f}")
        top.set_ylim(0, 0.43)
        bottom.plot(x, post_a, color=BLUE, linewidth=2, label="P(A | x)")
        bottom.plot(x, 1 - post_a, color=ORANGE, linewidth=2, label="P(B | x)")
        bottom.axhline(0.5, color=MUTED, linewidth=0.8, linestyle="--")
        bottom.set_ylim(-0.03, 1.03)
        bottom.set_xlabel("příznak x")
        bottom.annotate(f"hranice x = {boundary:.2f}", xy=(boundary, 0.5),
                        xytext=(boundary + 0.25, 0.62), color=TEXT, fontsize=9)
        if col == 0:
            top.set_ylabel("čitatel Bayesova pravidla")
            bottom.set_ylabel("aposteriorní pravděpodobnost")
    axes[0, 1].legend(loc="upper right", fontsize=9)
    axes[1, 1].legend(loc="center right", fontsize=9)
    fig.suptitle("Bayesovo pravidlo v 1D: hranice leží v průsečíku P(c) p(x | c); "
                 "vyšší P(A) ji posouvá směrem k třídě B", color=TEXT, y=1.0)
    fig.tight_layout()
    _save(fig, "bayes_1d_prior.png")


# --------------------------------------------------------------------------- #
#  2) Naivni (diagonalni) vs. plna kovariance                                 #
# --------------------------------------------------------------------------- #
def _cov_ellipse(mu: np.ndarray, cov: np.ndarray, n_sigma: float, **kw) -> Ellipse:
    """Elipsa n_sigma pro 2D Gauss s kovarianci cov (osy = vlastni vektory)."""
    vals, vecs = np.linalg.eigh(cov)
    angle = np.degrees(np.arctan2(vecs[1, 1], vecs[0, 1]))
    return Ellipse(mu, 2 * n_sigma * np.sqrt(vals[1]), 2 * n_sigma * np.sqrt(vals[0]),
                   angle=angle, fill=False, **kw)


def naive_vs_full_covariance() -> None:
    """Body versicolor (petal length/width) s elipsou diagonalniho a plneho Gausse."""
    iris = load_iris()
    x = iris.data[iris.target == 1][:, 2:4]
    mu = x.mean(axis=0)
    cov_full = np.cov(x.T, bias=True)
    cov_diag = np.diag(np.diag(cov_full))
    r = cov_full[0, 1] / np.sqrt(cov_full[0, 0] * cov_full[1, 1])

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.5), sharex=True, sharey=True)
    panels = (
        (cov_diag, "naivní Bayes: diagonální kovariance\n(2 rozptyly, korelace = 0)"),
        (cov_full, f"plná kovariance (QDA)\n(2 rozptyly + kovariance, r = {r:.2f})"),
    )
    for ax, (cov, title) in zip(axes, panels):
        ax.scatter(x[:, 0], x[:, 1], s=26, color=ORANGE, edgecolor=SURFACE, linewidth=0.7,
                   zorder=3)
        for n_sigma, style in ((1, "-"), (2, "--")):
            ax.add_patch(_cov_ellipse(mu, cov, n_sigma, edgecolor=TEXT, linewidth=1.5,
                                      linestyle=style))
        ax.plot(*mu, marker="+", color=TEXT, markersize=10, markeredgewidth=1.6)
        ax.set_title(title)
        ax.set_xlabel("petal length (cm)")
        ax.set_xlim(2.6, 5.6)
        ax.set_ylim(0.7, 2.0)
        ax.set_aspect("equal", adjustable="box")     # stejne meritko os = skutecny sklon
    axes[0].set_ylabel("petal width (cm)")
    axes[1].legend(handles=[Line2D([], [], color=TEXT, linewidth=1.5, label="1 sigma"),
                            Line2D([], [], color=TEXT, linewidth=1.5, linestyle="--",
                                   label="2 sigma")], loc="upper left")
    fig.suptitle("Kosatce versicolor: naivní předpoklad nemodeluje korelaci příznaků uvnitř třídy",
                 color=TEXT)
    fig.tight_layout()
    _save(fig, "naivni_vs_plna_kov.png")


# --------------------------------------------------------------------------- #
#  3) Base rate: 1000 pacientu ve screeningu                                  #
# --------------------------------------------------------------------------- #
def base_rate_screening() -> None:
    """Mrizka 1000 pacientu: prevalence 1 %, senzitivita 90 %, specificita 95 %."""
    n, prev, se, sp = 1000, 0.01, 0.90, 0.95
    n_sick = round(n * prev)                 # 10
    tp = round(n_sick * se)                  # 9
    fn = n_sick - tp                         # 1
    fp = round((n - n_sick) * (1 - sp))      # 50 (presne 49,5)
    tn = n - n_sick - fp                     # 940
    groups = [  # (pocet, barva, vypln, popisek)
        (tp, ORANGE, True, f"nemocný, test pozitivní (TP): {tp}"),
        (fn, ORANGE, False, f"nemocný, test negativní (FN): {fn}"),
        (fp, BLUE, True, f"zdravý, test pozitivní (FP): {fp}"),
        (tn, "#b8b8b8", False, f"zdravý, test negativní (TN): {tn}"),
    ]
    cols, rows = 50, 20
    idx = np.arange(n)
    gx, gy = idx % cols, rows - 1 - idx // cols

    fig, ax = plt.subplots(figsize=(11, 5.4))
    start = 0
    for count, color, filled, label in groups:
        sl = slice(start, start + count)
        ax.scatter(gx[sl], gy[sl], s=46, marker="o", linewidth=1.2,
                   facecolor=color if filled else SURFACE, edgecolor=color, label=label)
        start += count
    ax.set_xlim(-1, cols)
    ax.set_ylim(-1.2, rows)
    ax.set_aspect("equal")
    ax.axis("off")
    ppv = tp / (tp + fp)
    ax.set_title(f"1000 pacientů, prevalence 1 %, senzitivita 90 %, specificita 95 %\n"
                 f"z {tp + fp} pozitivních testů je nemocných jen {tp}: "
                 f"P(nemoc | +) = {tp}/{tp + fp} ≈ {100 * ppv:.0f} %", color=TEXT)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=2, fontsize=10,
              handletextpad=0.3, columnspacing=1.6)
    _save(fig, "base_rate_screening.png")


if __name__ == "__main__":
    bayes_1d_prior()
    naive_vs_full_covariance()
    base_rate_screening()
