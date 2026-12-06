# -*- coding: utf-8 -*-
"""Autorsky skript: generuje obrazky do docs/img/ pro README (NENI studentsky ukol).

Spousteni z korene repozitare:  python docs/code/gen_figures.py

Skript je zamerne nezavisly na src/ (studentske stuby): hustoty pocita primo
v NumPy / scipy, kosatce nacita ze sklearn. Obrazky se verzuji (docs/img/
neni v .gitignore).

Obrazky:
  bayes_1d_prior.png       -- Bayesovo pravidlo v 1D a posun hranice priorem
  naivni_vs_plna_kov.png   -- elipsa naivniho Bayese vs. plna kovariance (versicolor)
  base_rate_screening.png  -- 1000 osob: prevalence 2 %, Se 95 %, Sp 90 %
  vybaveni_1_hustoty.png   -- vybaveni noveho kosatce, krok 1: vysky Gaussovek p(x_f | c)
  vybaveni_2_kopce.png     -- krok 2: soucin = vyska 2D kopce P(c) p(x | c)
  vybaveni_3_vypocet.png   -- kroky 3-5: soucet logaritmu, argmax, normalizace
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
    """Mrizka 1000 osob: prevalence 2 %, senzitivita 95 %, specificita 90 %.

    Cisla jsou zamerne jina nez v papirovem prikladu 1, aby obrazek
    neprozrazoval jeho reseni.
    """
    n, prev, se, sp = 1000, 0.02, 0.95, 0.90
    n_sick = round(n * prev)                 # 20
    tp = round(n_sick * se)                  # 19
    fn = n_sick - tp                         # 1
    fp = round((n - n_sick) * (1 - sp))      # 98
    tn = n - n_sick - fp                     # 882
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
    ax.set_title(f"1000 osob, prevalence {100 * prev:.0f} %, senzitivita {100 * se:.0f} %, "
                 f"specificita {100 * sp:.0f} %\n"
                 f"z {tp + fp} pozitivních testů je nemocných jen {tp}: "
                 f"P(nemoc | +) = {tp}/{tp + fp} ≈ {100 * ppv:.0f} %", color=TEXT)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=2, fontsize=10,
              handletextpad=0.3, columnspacing=1.6)
    _save(fig, "base_rate_screening.png")


# --------------------------------------------------------------------------- #
#  4) Vybaveni jednoho vzorku krok za krokem                                  #
# --------------------------------------------------------------------------- #
def _fmt(value: float, decimals: int) -> str:
    """Cislo s desetinnou carkou a typografickym minusem."""
    return f"{value:.{decimals}f}".replace("-", "−").replace(".", ",")


def _fmt_small(value: float) -> str:
    """Kladne cislo; velmi male hodnoty ve vedeckem zapisu (mathtext)."""
    if value >= 1e-3:
        return _fmt(value, 3)
    exp = int(np.floor(np.log10(value)))
    return f"${value / 10 ** exp:.1f}".replace(".", "{,}") + f"\\cdot10^{{{exp}}}$"


def inference_walkthrough() -> None:
    """Novy kosatec: p(x_f | c) kazdeho priznaku, 2D kopce P(c) p(x | c), tabulka jll."""
    iris = load_iris()
    x_all, y_all = iris.data[:, 2:4], iris.target
    names = list(iris.target_names)
    colors = (BLUE, ORANGE, AQUA)
    k = len(names)
    feats = ("délka okvětního lístku [cm]", "šířka okvětního lístku [cm]")
    x0 = np.array([5.3, 1.5])                    # smysleny novy kvet (neni v datech)

    # Trenink metodou maximalni verohodnosti (vychyleny rozptyl, jako np.var).
    mu = np.array([x_all[y_all == c].mean(axis=0) for c in range(k)])
    var = np.array([x_all[y_all == c].var(axis=0) for c in range(k)])
    prior = np.array([np.mean(y_all == c) for c in range(k)])
    lp = norm.logpdf(x0, mu, np.sqrt(var))        # (k, 2): log p(x_f | c)
    jll = np.log(prior) + lp.sum(axis=1)
    m = jll.max()
    log_evidence = m + np.log(np.exp(jll - m).sum())
    post = np.exp(jll - log_evidence)
    pred = int(np.argmax(jll))
    fav = lp.argmax(axis=0)

    xs_lbl = ("x₁", "x₂")
    title_x = f"x = ({_fmt(x0[0], 1)}; {_fmt(x0[1], 1)}) cm"

    # Krok 1: jedna osa na priznak, body ve vysce krivek v hodnote vzorku.
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.9))
    for f, ax in enumerate(axes):
        xs = np.linspace(x_all[:, f].min() - 0.3, x_all[:, f].max() + 0.3, 600)
        for c in range(k):
            dens = norm.pdf(xs, mu[c, f], np.sqrt(var[c, f]))
            h = float(np.exp(lp[c, f]))
            ax.plot(xs, dens, color=colors[c], linewidth=1.8,
                    label=f"{names[c]}: {_fmt_small(h)}")
            ax.scatter([x0[f]], [h], s=40, color=colors[c], edgecolor=TEXT, linewidth=0.8,
                       zorder=5)
        ax.axvline(x0[f], color=TEXT, linewidth=1.0, linestyle="--", zorder=1)
        ax.set_xlabel(feats[f])
        ax.set_ylabel(f"p({xs_lbl[f]} | c)")
        ax.set_title(f"{xs_lbl[f]} = {_fmt(x0[f], 1)}: nejvýše leží {names[fav[f]]}",
                     fontsize=10, loc="left")
        ax.legend(loc="upper left", bbox_to_anchor=(0.2 if f == 0 else 0.55, 1.0),
                  fontsize=8.5, title=f"výška v {xs_lbl[f]}", title_fontsize=8.5,
                  frameon=True, facecolor=SURFACE, edgecolor="none", framealpha=1.0)
    fig.suptitle(f"Krok 1 – nový kosatec {title_x}: výška Gaussovy křivky každé třídy "
                 "v hodnotě příznaku", color=TEXT, fontsize=11.5)
    fig.tight_layout()
    _save(fig, "vybaveni_1_hustoty.png")

    # Krok 2: vrstevnice kopcu P(c) p(x | c), carkovane ve vysce vzorku.
    fig, ax = plt.subplots(figsize=(8.0, 5.4))
    g0 = np.linspace(0.5, 7.5, 300)
    g1 = np.linspace(-0.2, 2.8, 300)
    gx, gy = np.meshgrid(g0, g1)
    for c in range(k):
        z = (np.log(prior[c]) + norm.logpdf(gx, mu[c, 0], np.sqrt(var[c, 0]))
             + norm.logpdf(gy, mu[c, 1], np.sqrt(var[c, 1])))
        ax.scatter(x_all[y_all == c, 0], x_all[y_all == c, 1], s=12, color=colors[c],
                   alpha=0.35, edgecolor="none")
        ax.contour(gx, gy, z, levels=z.max() - np.array([4.5, 2.0, 0.5]), colors=colors[c],
                   linewidths=(0.7, 1.0, 1.3), linestyles="solid")
        if post[c] > 1e-6:
            ax.contour(gx, gy, z, levels=[jll[c]], colors=colors[c], linewidths=2.0,
                       linestyles="--")
    ax.scatter([x0[0]], [x0[1]], marker="*", s=260, color=TEXT, zorder=6)
    ax.annotate(f"nový vzorek x\npredikce: {names[pred]}", x0, xytext=(40, -70),
                textcoords="offset points", fontsize=9.5, color=TEXT, ha="center",
                va="top", arrowprops=dict(arrowstyle="-", color=TEXT, linewidth=0.8))
    ax.legend(handles=[Line2D([], [], color=colors[c], linewidth=1.5, label=names[c])
                       for c in range(k)]
              + [Line2D([], [], color=MUTED, linewidth=2.0, linestyle="--",
                        label="vrstevnice ve výšce vzorku")], loc="upper left", fontsize=9)
    ax.set_xlabel(feats[0])
    ax.set_ylabel(feats[1])
    ax.set_title("Krok 2 – součin p(x₁ | c)·p(x₂ | c) je výška 2D „kopce“ třídy v bodě x\n"
                 "(plné vrstevnice: kopce tříd, elipsy rovnoběžné s osami)",
                 fontsize=11, loc="left")
    fig.tight_layout()
    _save(fig, "vybaveni_2_kopce.png")

    # Kroky 3-5: tabulka logaritmu, jll, argmax a P(c | x).
    fig, ax = plt.subplots(figsize=(11.5, 3.6))
    ax.axis("off")
    ax.grid(False)
    header = ["třída", "log p(x₁ | c)", "log p(x₂ | c)", "log P(c)", "jll (součet)",
              "P(c | x)"]
    xs_col = [0.0, 0.3, 0.45, 0.58, 0.73, 0.88]      # trida vlevo, cisla zarovnana vpravo
    aligns = ["left"] + ["right"] * 5
    for xc, h, al in zip(xs_col, header, aligns):
        ax.text(xc, 0.9, h, fontsize=10, fontweight="bold", color=TEXT, ha=al, va="bottom",
                transform=ax.transAxes)
    ax.plot([0, 0.9], [0.88, 0.88], color=MUTED, linewidth=0.8, transform=ax.transAxes)
    for c in range(k):
        yy = 0.76 - 0.13 * c
        if c == pred:
            ax.add_patch(plt.Rectangle((-0.01, yy - 0.045), 0.91, 0.12, color=colors[c],
                                       alpha=0.15, transform=ax.transAxes, linewidth=0))
        vals = [names[c], _fmt(lp[c, 0], 2), _fmt(lp[c, 1], 2), _fmt(np.log(prior[c]), 3),
                _fmt(jll[c], 2), _fmt_small(post[c])]
        for j, (xc, v) in enumerate(zip(xs_col, vals)):
            bold = j == 4 or (j in (1, 2) and fav[j - 1] == c)
            ax.text(xc, yy, v, fontsize=10, color=TEXT, transform=ax.transAxes, ha=aligns[j],
                    fontweight="bold" if bold else "normal")
    order = np.argsort(jll)[::-1]
    ax.text(0.0, 0.3,
            f"Tučně ve sloupcích příznaků: třída, kterou by zvolil příznak sám – příznak 1 "
            f"svědčí pro {names[fav[0]]}, příznak 2 pro {names[fav[1]]}.\n"
            f"Rozhodne součet jll = log P(c) + log p(x₁ | c) + log p(x₂ | c): "
            f"{_fmt(jll[order[0]], 2)} > {_fmt(jll[order[1]], 2)}, "
            f"predict = argmax jll = {names[pred]} (podbarvený řádek).\n"
            f"exp(jll) = P(c)·p(x | c) je hustota, ne pravděpodobnost. predict_proba ji "
            f"normalizuje přes evidenci:\n"
            f"log p(x) = log Σ exp(jll) = {_fmt(log_evidence, 3)} (log-sum-exp), "
            f"P(c | x) = exp(jll − log p(x)).",
            fontsize=9.8, color=TEXT, va="top", transform=ax.transAxes, linespacing=1.6)
    ax.set_title("Kroky 3–5 – součet logaritmů (predict_joint_log_proba), argmax (predict) "
                 "a normalizace (predict_proba)", fontsize=11, loc="left", color=TEXT,
                 pad=16)
    _save(fig, "vybaveni_3_vypocet.png")


if __name__ == "__main__":
    bayes_1d_prior()
    naive_vs_full_covariance()
    base_rate_screening()
    inference_walkthrough()
