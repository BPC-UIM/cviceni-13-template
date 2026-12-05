"""Vykreslovani grafu cviceni 13 (PREDVYPLNENO).

Funkce nedostavaji model, ale jen jeho vystupy nebo funkce (``proba_fn``,
``joint_log_fn``) a parametry (``theta``, ``var``) -- ``dataio`` tak nezavisi
na studentskem balicku ``src`` (smer zavislosti ``utils`` -> ``src``,
``dataio``).

Barvy trid jsou pevne v poradi trid (trida 0 = modra, 1 = oranzova,
2 = zelenomodra), takze tataz trida ma ve vsech grafech stejnou barvu.
"""

from __future__ import annotations

import os
from typing import Callable

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import Ellipse, Patch  # noqa: E402

CLASS_COLORS = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17")
TEXT = "#191919"
TEXT_MUTED = "#666666"
GRID = "#e5e5e5"
SURFACE = "#ffffff"

plt.rcParams.update({
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "axes.edgecolor": TEXT_MUTED,
    "axes.labelcolor": TEXT,
    "axes.titlecolor": TEXT,
    "xtick.color": TEXT_MUTED,
    "ytick.color": TEXT_MUTED,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "font.size": 10,
})

Array = np.ndarray


def _color(i: int) -> str:
    """Barva tridy s indexem ``i`` (pevne poradi, necykli se pro <= 6 trid)."""
    if i >= len(CLASS_COLORS):
        raise ValueError(f"grafy podporuji nejvyse {len(CLASS_COLORS)} trid")
    return CLASS_COLORS[i]


def _save(fig: plt.Figure, path: str) -> None:
    """Ulozi obrazek (vcetne vytvoreni slozky) a zavre ho."""
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def _grid(x: Array, n: int = 200, pad: float = 0.15) -> tuple[Array, Array, Array]:
    """Pravidelna mrizka pres rozsah 2D dat s okrajem ``pad`` (podil rozsahu).

    Navratova hodnota
    -----------------
    tuple
        ``(gx, gy, body)`` -- matice souradnic ``(n, n)`` a body mrizky ``(n*n, 2)``.
    """
    lo, hi = x.min(axis=0), x.max(axis=0)
    span = hi - lo
    lo, hi = lo - pad * span, hi + pad * span
    gx, gy = np.meshgrid(np.linspace(lo[0], hi[0], n), np.linspace(lo[1], hi[1], n))
    return gx, gy, np.column_stack([gx.ravel(), gy.ravel()])


def _class_legend(class_names: list[str]) -> list[Patch]:
    """Polozky legendy -- jedna barva na tridu."""
    return [Patch(color=_color(i), label=name) for i, name in enumerate(class_names)]


# --------------------------------------------------------------------------- #
#  Cast A -- 2D intuice                                                       #
# --------------------------------------------------------------------------- #
def plot_class_histograms(x: Array, y: Array, feature_names: list[str],
                          class_names: list[str], path: str, title: str,
                          theta: Array | None = None, var: Array | None = None) -> None:
    """Histogramy kazdeho priznaku zvlast pro kazdou tridu, volitelne s Gaussovymi krivkami.

    Bez ``theta``/``var`` slouzi k vizualni kontrole, zda tridne podminena
    rozdeleni pripominaji Gaussovu krivku. S nimi ukazuje, co se naivni
    Bayes naucil: jednu krivku ``N(mu, var)`` na priznak a tridu.

    Parametry
    ---------
    x : np.ndarray
        Priznaky, tvar ``(n, d)``.
    y : np.ndarray
        Tridy ``0 .. k-1``, tvar ``(n,)``.
    feature_names, class_names : list[str]
        Popisky priznaku a trid.
    path : str
        Cesta k vystupnimu .png.
    title : str
        Nadpis obrazku.
    theta, var : np.ndarray | None
        Stredni hodnoty a rozptyly modelu, tvar ``(k, d)``.
    """
    d = x.shape[1]
    classes = np.unique(y)
    fig, axes = plt.subplots(1, d, figsize=(5.2 * d, 3.8), squeeze=False)
    for f, ax in enumerate(axes[0]):
        bins = np.linspace(x[:, f].min(), x[:, f].max(), 31)
        for i, c in enumerate(classes):
            ax.hist(x[y == c, f], bins=bins, density=True, color=_color(i), alpha=0.35,
                    edgecolor=SURFACE, linewidth=0.6, label=class_names[i])
            if theta is not None and var is not None:
                lo, hi = bins[0] - 0.1 * (bins[-1] - bins[0]), bins[-1] + 0.1 * (bins[-1] - bins[0])
                t = np.linspace(lo, hi, 400)
                pdf = np.exp(-0.5 * (t - theta[i, f]) ** 2 / var[i, f]) \
                    / np.sqrt(2 * np.pi * var[i, f])
                ax.plot(t, pdf, color=_color(i), linewidth=2)
        ax.set_xlabel(feature_names[f])
        ax.set_ylabel("hustota")
    handles = _class_legend(class_names)
    if theta is not None:
        handles.append(plt.Line2D([], [], color=TEXT_MUTED, linewidth=2, label="N(mu, var) modelu"))
    fig.suptitle(title, color=TEXT)
    fig.tight_layout()
    fig.legend(handles=handles, loc="upper center", ncol=len(handles),
               bbox_to_anchor=(0.5, 0.0))
    _save(fig, path)


def plot_posterior_map(proba_fn: Callable[[Array], Array], x: Array, y: Array,
                       feature_names: list[str], class_names: list[str], path: str,
                       title: str, theta: Array | None = None,
                       var: Array | None = None) -> None:
    """2D mapa aposteriornich pravdepodobnosti s hranicemi trid a elipsami Gaussu.

    Barva pozadi je smes barev trid vazena ``P(c | x)``: syta barva = model
    si je jisty, vybledla smes = nejistota (okoli hranice). Cerne cary jsou
    hranice, kde se meni nejpravdepodobnejsi trida. Elipsy (1 a 2 sigma)
    ukazuji naucene Gaussy -- jejich osy jsou VZDY rovnobezne s osami grafu,
    protoze naivni Bayes korelaci priznaku uvnitr tridy nemodeluje.

    Parametry
    ---------
    proba_fn : Callable
        Funkce ``x (m, 2) -> P(c | x) (m, k)``.
    x, y : np.ndarray
        Body k vykresleni (``(n, 2)``) a jejich tridy ``0 .. k-1``.
    feature_names, class_names : list[str]
        Popisky os a trid.
    path, title : str
        Vystupni soubor a nadpis.
    theta, var : np.ndarray | None
        Parametry Gaussu ``(k, 2)`` pro elipsy.
    """
    gx, gy, pts = _grid(x)
    proba = proba_fn(pts)
    k = proba.shape[1]
    rgb = np.array([matplotlib.colors.to_rgb(_color(i)) for i in range(k)])
    mix = proba @ rgb
    mix = 0.45 * mix + 0.55 * np.ones(3)            # zesvetleni, aby body byly citelne
    img = mix.reshape(gx.shape + (3,))
    labels = proba.argmax(axis=1).reshape(gx.shape)

    fig, ax = plt.subplots(figsize=(7.2, 5.8))
    ax.imshow(img, origin="lower", extent=(gx.min(), gx.max(), gy.min(), gy.max()),
              aspect="auto", interpolation="bilinear")
    ax.contour(gx, gy, labels, levels=np.arange(k) + 0.5, colors=TEXT, linewidths=1.2)
    if theta is not None and var is not None:
        for i in range(k):
            for n_sigma, style in ((1, "-"), (2, "--")):
                ax.add_patch(Ellipse(theta[i], 2 * n_sigma * np.sqrt(var[i, 0]),
                                     2 * n_sigma * np.sqrt(var[i, 1]), fill=False,
                                     edgecolor=_color(i), linewidth=1.6, linestyle=style))
    for i in range(k):
        m = y == i
        ax.scatter(x[m, 0], x[m, 1], s=30, color=_color(i), edgecolor=SURFACE,
                   linewidth=0.8, label=class_names[i], zorder=3)
    ax.set_xlim(gx.min(), gx.max())
    ax.set_ylim(gy.min(), gy.max())
    ax.set_xlabel(feature_names[0])
    ax.set_ylabel(feature_names[1])
    ax.grid(False)
    handles = _class_legend(class_names) + [
        plt.Line2D([], [], color=TEXT, linewidth=1.2, label="hranice trid"),
        plt.Line2D([], [], color=TEXT_MUTED, linewidth=1.6, label="elipsa 1 sigma"),
        plt.Line2D([], [], color=TEXT_MUTED, linewidth=1.6, linestyle="--",
                   label="elipsa 2 sigma"),
    ]
    ax.legend(handles=handles, loc="upper left", frameon=True, facecolor=SURFACE,
              edgecolor=GRID, framealpha=0.9)
    ax.set_title(title)
    _save(fig, path)


def _style_3d(ax: plt.Axes, feature_names: list[str], zlabel: str) -> None:
    """Spolecne popisky a vzhled 3D os."""
    ax.set_xlabel(feature_names[0], labelpad=6)
    ax.set_ylabel(feature_names[1], labelpad=6)
    ax.set_zlabel(zlabel, labelpad=6)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_facecolor(SURFACE)
        axis.pane.set_edgecolor(GRID)
    ax.view_init(elev=28, azim=-125)


def plot_density_landscape_3d(joint_log_fn: Callable[[Array], Array], x: Array, y: Array,
                              feature_names: list[str], class_names: list[str], path: str,
                              title: str, log_depth: float = 12.0) -> None:
    """3D graf horni obalky ``max_c P(c) p(x | c)`` nad rovinou dvou priznaku.

    Klasifikator v kazdem bode zvoli tridu s nejvyssi hodnotou
    ``P(c) p(x | c)``. Vykresluje se proto horni obalka (maximum pres tridy)
    obarvena tridou, ktera maxima dosahuje; zmena barvy oznacuje hranici trid.

    Levy panel: ``P(c) p(x | c) = exp(log P(c) + log p(x | c))``, tedy citatel
    Bayesova pravidla. Trida s malym rozptylem ma uzke a vysoke maximum,
    protoze integral hustoty je vzdy roven jedne.

    Pravy panel: tataz funkce v logaritmu, ``log P(c) + log p(x | c)``, tedy
    hodnota, kterou vraci ``predict_joint_log_proba``. Plochy jednotlivych trid
    jsou konkavni paraboloidy. Obalka je zdola oriznuta ``log_depth`` jednotek
    pod svym maximem, jinak by daleko od dat klesla k hodnotam okolo -1000.

    Parametry
    ---------
    joint_log_fn : Callable
        Funkce ``x (m, 2) -> log P(c) + log p(x | c) (m, k)``.
    x, y : np.ndarray
        Body (``(n, 2)``) a tridy ``0 .. k-1``.
    feature_names, class_names : list[str]
        Popisky os a trid.
    path, title : str
        Vystupni soubor a nadpis.
    log_depth : float, optional
        Jak hluboko pod maximem se logaritmicka krajina orizne (vykreslovaci detail).
    """
    gx, gy, pts = _grid(x, n=150)
    jll = joint_log_fn(pts)
    env_log = jll.max(axis=1)
    floor = env_log.max() - log_depth
    winner = jll.argmax(axis=1)
    fig = plt.figure(figsize=(14, 6.4))
    panels = (
        (np.exp(env_log), 0.0, "linearne", "P(c) p(x | c)"),
        (np.maximum(env_log, floor), floor, "v logaritmu", "log P(c) + log p(x | c)"),
    )
    for p, (z, z0, label, zlabel) in enumerate(panels):
        ax = fig.add_subplot(1, 2, p + 1, projection="3d")
        _envelope_surface(ax, gx, gy, z, winner, z0, float(z.max()))
        _scatter_floor(ax, x, y, z0)
        _style_3d(ax, feature_names, zlabel)
        ax.set_title(f"{label}: {zlabel}", color=TEXT)
    fig.axes[0].legend(handles=_class_legend(class_names), loc="upper left")
    fig.suptitle(title, color=TEXT, y=0.98)
    _save(fig, path)


def _envelope_surface(ax: plt.Axes, gx: Array, gy: Array, z: Array, winner: Array,
                      lo: float, hi: float) -> None:
    """Plocha ``z`` obarvena vitezici tridou; nizka mista jsou vybledla.

    Parametry
    ---------
    ax : Axes3D
        Osy, do kterych se kresli.
    gx, gy : np.ndarray
        Mrizka ``(n, n)``.
    z : np.ndarray
        Vyska v bodech mrizky, tvar ``(n*n,)``.
    winner : np.ndarray
        Index vitezici tridy v bodech mrizky, tvar ``(n*n,)``.
    lo, hi : float
        Rozsah vysek pro zesvetleni (``lo`` = nejsvetlejsi).
    """
    rgb = np.array([matplotlib.colors.to_rgb(_color(i)) for i in range(winner.max() + 1)])
    t = np.clip((z - lo) / max(hi - lo, 1e-12), 0.0, 1.0) ** 0.6
    colors = rgb[winner] * (0.25 + 0.75 * t[:, None]) + (0.75 - 0.75 * t[:, None])
    colors = np.clip(colors, 0.0, 1.0).reshape(gx.shape + (3,))
    ax.plot_surface(gx, gy, z.reshape(gx.shape), facecolors=colors, linewidth=0,
                    antialiased=False, rcount=gx.shape[0], ccount=gx.shape[1], shade=True)


def _scatter_floor(ax: plt.Axes, x: Array, y: Array, z0: float) -> None:
    """Trenovaci body promitnute do roviny ``z = z0``."""
    for i in np.unique(y):
        m = y == i
        ax.scatter(x[m, 0], x[m, 1], np.full(m.sum(), z0), s=9, color=_color(int(i)),
                   depthshade=False)


# --------------------------------------------------------------------------- #
#  Cast B -- vyhodnoceni                                                      #
# --------------------------------------------------------------------------- #
def plot_confusion_matrix(cm: Array, class_names: list[str], path: str, title: str) -> None:
    """Matice zamen jako heatmapa s pocty v bunkach (radky = skutecnost).

    Parametry
    ---------
    cm : np.ndarray
        Matice ``(k, k)`` typu ``int``.
    class_names : list[str]
        Popisky radku a sloupcu.
    path, title : str
        Vystupni soubor a nadpis.
    """
    cm = np.asarray(cm)
    k = cm.shape[0]
    cmap = LinearSegmentedColormap.from_list("blues", ["#f4f8fd", "#1b64be"])
    fig, ax = plt.subplots(figsize=(1.6 * k + 2.2, 1.4 * k + 1.6))
    ax.imshow(cm, cmap=cmap, vmin=0, vmax=max(int(cm.max()), 1))
    for i in range(k):
        for j in range(k):
            dark = cm[i, j] > 0.55 * cm.max()
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=13,
                    color=SURFACE if dark else TEXT)
    ax.set_xticks(range(k), class_names)
    ax.set_yticks(range(k), class_names)
    ax.set_xlabel("predikovana trida")
    ax.set_ylabel("skutecna trida")
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title(title)
    _save(fig, path)


def plot_model_comparison(names: list[str], accuracies: list[float], path: str,
                          title: str, baseline: float | None = None) -> None:
    """Vodorovne sloupce testovaci accuracy modelu, volitelne s carou baseline.

    Parametry
    ---------
    names : list[str]
        Jmena modelu (poradi = poradi sloupcu shora dolu).
    accuracies : list[float]
        Testovaci accuracy, hodnoty z ``[0, 1]``.
    path, title : str
        Vystupni soubor a nadpis.
    baseline : float | None
        Accuracy baseline; vykresli se jako svisla prerusovana cara.
    """
    fig, ax = plt.subplots(figsize=(7.5, 0.55 * len(names) + 1.4))
    pos = np.arange(len(names))[::-1]
    ax.barh(pos, accuracies, height=0.55, color=CLASS_COLORS[0])
    for p, acc in zip(pos, accuracies):
        ax.text(acc + 0.01, p, f"{acc:.3f}", va="center", color=TEXT)
    if baseline is not None:
        ax.axvline(baseline, color=TEXT_MUTED, linestyle="--", linewidth=1.2)
    ax.set_yticks(pos, names)
    ax.set_xlim(0, 1.08)
    ax.set_xlabel("accuracy na testovacich datech"
                  + (" (prerusovana cara = baseline)" if baseline is not None else ""))
    ax.grid(axis="y", visible=False)
    ax.set_title(title)
    _save(fig, path)
