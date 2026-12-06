"""Tridne podminena rozdeleni ``p(x | c)`` jako zamenitelne strategie.

Naivni Bayesuv klasifikator potrebuje pro kazdou tridu ``c`` model
rozdeleni priznaku ``p(x | c)``. Tvar tohoto rozdeleni zavisi na typu
priznaku: spojite priznaky (rozmery bunek, delky okvetnich listku) se
modeluji Gaussovou krivkou, binarni napr. Bernoulliho rozdelenim, pocty
slov multinomickym rozdelenim. Klasifikator sam se nemeni -- meni se jen
strategie, ktera umi dve veci:

* ``fit(xc, var_floor)`` -- odhadne parametry rozdeleni ze vzorku JEDNE tridy,
* ``log_prob(x)`` -- vrati ``log p(x | c)`` kazdeho vzorku.

Vzor Strategy + Factory (stejne jako jadra v cv12 nebo inicializatory v cv3):
strategie maji spolecne rozhrani ``LikelihoodStrategy`` a tovarni funkce
``make_likelihood`` vybere strategii podle retezce z ``config.yaml``.
V tomto cviceni je v registru jedina strategie -- ``"gaussian"`` -- dalsi
(napr. Bernoulliho pro binarni priznaky) by se pridala bez zasahu do
``GaussianNB``.

"Naivni" predpoklad podminene nezavislosti priznaku je v ``log_prob``:
log-hustota vektoru je SOUCET log-hustot jednotlivych priznaku.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class LikelihoodStrategy(ABC):
    """Spolecne rozhrani tridne podminenych rozdeleni ``p(x | c)`` (PREDVYPLNENO).

    Jedna instance strategie = rozdeleni JEDNE tridy. ``GaussianNB`` si
    proto pri ``fit`` vytvori tolik instanci, kolik je trid.

    Atributy tridy
    --------------
    name : str
        Jmeno strategie v registru ``make_likelihood`` (a v ``config.yaml``);
        uklada se spolu s modelem, aby sel model nacist.
    state_keys : tuple[str, ...]
        Jmena atributu, ktere tvori naucene parametry strategie (pouzivaji
        je ``state_dict`` a ``load_state_dict`` pri ukladani modelu).
    """

    name: str = ""
    state_keys: tuple[str, ...] = ()

    @abstractmethod
    def fit(self, xc: np.ndarray, var_floor: float) -> "LikelihoodStrategy":
        """Odhadne parametry rozdeleni ze vzorku jedne tridy.

        Parametry
        ---------
        xc : np.ndarray
            Vzorky jedne tridy, tvar ``(n_c, d)``.
        var_floor : float
            Mala kladna konstanta, ktera se pricita k rozptylum (stabilizace,
            aby se nikdy nedelilo nulou); spocita ji ``GaussianNB``.

        Navratova hodnota
        -----------------
        LikelihoodStrategy
            ``self``.
        """

    @abstractmethod
    def log_prob(self, x: np.ndarray) -> np.ndarray:
        """Logaritmus tridne podminene hustoty ``log p(x | c)`` kazdeho vzorku.

        Parametry
        ---------
        x : np.ndarray
            Vzorky, tvar ``(m, d)``.

        Navratova hodnota
        -----------------
        np.ndarray
            ``log p(x_i | c)``, tvar ``(m,)``.
        """

    def state_dict(self) -> dict[str, np.ndarray]:
        """Naucene parametry jako slovnik ``jmeno -> pole`` (pro ``GaussianNB.save``)."""
        return {key: np.asarray(getattr(self, key)) for key in self.state_keys}

    def load_state_dict(self, state: dict[str, np.ndarray]) -> "LikelihoodStrategy":
        """Nastavi naucene parametry ze slovniku (pro ``GaussianNB.load``).

        Parametry
        ---------
        state : dict[str, np.ndarray]
            Slovnik se vsemi klici ze ``state_keys``.

        Navratova hodnota
        -----------------
        LikelihoodStrategy
            ``self``.
        """
        missing = [key for key in self.state_keys if key not in state]
        if missing:
            raise ValueError(f"{type(self).__name__}: ve stavu chybi klice {missing}")
        for key in self.state_keys:
            setattr(self, key, np.asarray(state[key], dtype=float))
        return self

    def __repr__(self) -> str:
        """Citelny zapis strategie, napr. ``GaussianLikelihood()``."""
        return f"{type(self).__name__}()"


class GaussianLikelihood(LikelihoodStrategy):
    """Diagonalni Gauss: kazdy priznak ma vlastni normalni rozdeleni ``N(mu_f, var_f)``.

    Hustota jednoho priznaku::

        p(x_f | c) = 1 / sqrt(2 pi var_f) * exp(-(x_f - mu_f)^2 / (2 var_f))

    a jeji logaritmus::

        log p(x_f | c) = -1/2 * ( log(2 pi var_f) + (x_f - mu_f)^2 / var_f )

    Naivni predpoklad: ``log p(x | c) = sum_f log p(x_f | c)``. Geometricky to
    znamena, ze vrstevnice hustoty jsou elipsy s osami ROVNOBEZNYMI s osami
    souradnic -- korelaci priznaku uvnitr tridy model nevidi.

    Atributy (po ``fit``)
    ---------------------
    mu_ : np.ndarray
        Stredni hodnoty priznaku, tvar ``(d,)``.
    var_ : np.ndarray
        Rozptyly priznaku vcetne ``var_floor``, tvar ``(d,)``.
    """

    name = "gaussian"
    state_keys = ("mu_", "var_")

    def __init__(self) -> None:
        """Pripravi prazdne parametry (PREDVYPLNENO)."""
        self.mu_: np.ndarray | None = None
        self.var_: np.ndarray | None = None

    def fit(self, xc: np.ndarray, var_floor: float) -> "GaussianLikelihood":
        """Odhadne ``mu_`` a ``var_`` kazdeho priznaku ze vzorku jedne tridy (UKOL).

        Postup:

        1. ``mu_`` = prumer kazdeho sloupce ``xc`` (tvar ``(d,)``).
        2. ``var_`` = rozptyl kazdeho sloupce ``xc`` (vychyleny odhad, tj. delime
           ``n_c``, ne ``n_c - 1`` -- vychozi chovani ``np.var``) PLUS ``var_floor``.
        3. Vratte ``self``.

        Parametry
        ---------
        xc : np.ndarray
            Vzorky jedne tridy, tvar ``(n_c, d)``.
        var_floor : float
            Stabilizacni konstanta ``>= 0`` pricitana ke vsem rozptylum.

        Navratova hodnota
        -----------------
        GaussianLikelihood
            ``self``.
        """
        # assert  Ověřte, že xc je matice np.ndarray (ndim == 2)
        # assert  Ověřte, že třída má alespoň jeden vzorek
        raise NotImplementedError(
            "Ukol: doplnte GaussianLikelihood.fit -- stredni hodnota a rozptyl kazdeho "
            "priznaku jedne tridy (+ var_floor)."
        )

    def log_prob(self, x: np.ndarray) -> np.ndarray:
        """``log p(x | c)`` kazdeho vzorku jako soucet log-hustot priznaku (UKOL).

        Postup (vse vektorove, bez smycek):

        1. Pro kazdy vzorek a kazdy priznak spoctete
           ``-1/2 * ( log(2 pi var_f) + (x_f - mu_f)^2 / var_f )`` -- matice
           tvaru ``(m, d)`` (``mu_`` a ``var_`` tvaru ``(d,)`` se k radkum
           pricitaji broadcastingem).
        2. Sectete pres priznaky (``axis=1``) -- to je naivni predpoklad.

        Parametry
        ---------
        x : np.ndarray
            Vzorky, tvar ``(m, d)``.

        Navratova hodnota
        -----------------
        np.ndarray
            Tvar ``(m,)``.
        """
        # assert  Ověřte, že strategie je naučená (mu_ a var_ nejsou None)
        # assert  Ověřte, že x má tvar (m, d) se stejným d jako mu_
        raise NotImplementedError(
            "Ukol: doplnte GaussianLikelihood.log_prob -- log-hustota kazdeho priznaku "
            "a jejich soucet pres priznaky (naivni predpoklad)."
        )

    def __repr__(self) -> str:
        """Citelny zapis strategie."""
        return "GaussianLikelihood()"


def make_likelihood(name: str) -> LikelihoodStrategy:
    """Tovarni funkce: vytvori novou strategii podle jmena z ``config.yaml`` (UKOL).

    Registr jmen (slovnik ``jmeno -> trida``):

    ============ ======================
    jmeno        trida
    ============ ======================
    ``gaussian`` ``GaussianLikelihood``
    ============ ======================

    Parametry
    ---------
    name : str
        Jmeno strategie.

    Navratova hodnota
    -----------------
    LikelihoodStrategy
        NOVA instance zvolene strategie (kazde volani vraci jiny objekt --
        ``GaussianNB`` potrebuje jednu instanci na tridu).

    Vyjimky
    -------
    ``ValueError``:
        Pokud ``name`` neni v registru (hlaska vyjmenuje povolena jmena).
    """
    raise NotImplementedError(
        "Ukol: doplnte make_likelihood -- tovarni funkce, ktera podle jmena z config.yaml "
        "vytvori novou strategii (registr v docstringu)."
    )
