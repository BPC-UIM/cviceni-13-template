"""Naivni Bayesuv klasifikator (Gaussian Naive Bayes) v cistem NumPy.

Bayesovo pravidlo pro klasifikaci::

    P(c | x) = P(c) * p(x | c) / p(x)   ~   P(c) * p(x | c)

Jmenovatel ``p(x)`` je pro vsechny tridy stejny, pro vyber tridy ho tedy
nepotrebujeme. Trenink (``fit``) odhadne z dat:

* apriorni pravdepodobnosti trid ``P(c)`` = podil trenovacich vzorku tridy,
* tridne podminena rozdeleni ``p(x | c)`` -- jednu strategii
  (``LikelihoodStrategy``) na tridu, ta si odhadne vlastni parametry.

Vybaveni (``predict``) pocita pro kazdy vzorek a kazdou tridu
``log P(c) + log p(x | c)`` (sdruzeny logaritmus, "joint log likelihood")
a vybere tridu s maximem. Pracuje se v logaritmech: soucin desitek malych
hustot by v pocitaci podtekl na nulu, soucet jejich logaritmu ne.

Jmena atributu a metod odpovidaji ``sklearn.naive_bayes.GaussianNB``
(``classes_``, ``class_prior_``, ``theta_``, ``var_``,
``predict_joint_log_proba``, ``predict_proba``), takze vlastni implementaci
lze s knihovnou primo porovnat.

Dependency injection: klasifikator si strategii NEVYBIRA sam. Dostane do
konstruktoru hotovou tovarnu ``likelihood_factory`` (funkci bez argumentu,
ktera pri kazdem zavolani vrati novou strategii) -- zamena gaussovskeho
rozdeleni za jine tedy nevyzaduje zadnou zmenu teto tridy.
"""

from __future__ import annotations

import os
from typing import Callable

import numpy as np

from src.base import BaseClassifier
from src.likelihood import LikelihoodStrategy, make_likelihood


class GaussianNB(BaseClassifier):
    """Naivni Bayes s tridne podminenymi rozdelenimi z injektovane tovarny.

    Atributy (po ``fit``)
    ---------------------
    classes_ : np.ndarray
        Serazene unikatni tridy, tvar ``(k,)``.
    class_prior_ : np.ndarray
        Apriorni pravdepodobnosti ``P(c)``, tvar ``(k,)``, soucet 1.
    likelihoods_ : list[LikelihoodStrategy]
        Naucena rozdeleni ``p(x | c)``, jedno na tridu (ve stejnem poradi
        jako ``classes_``).
    """

    def __init__(self, likelihood_factory: Callable[[], LikelihoodStrategy],
                 var_smoothing: float = 1e-9) -> None:
        """Ulozi tovarnu strategii a stabilizacni konstantu (PREDVYPLNENO).

        Parametry
        ---------
        likelihood_factory : Callable[[], LikelihoodStrategy]
            Funkce bez argumentu vracejici NOVOU strategii, napr.
            ``functools.partial(make_likelihood, "gaussian")`` nebo primo
            trida ``GaussianLikelihood``.
        var_smoothing : float, optional
            Podil nejvetsiho rozptylu priznaku pricitany ke vsem rozptylum
            (stejny vyznam jako ve ``sklearn``), ``>= 0``.
        """
        if not callable(likelihood_factory):
            raise TypeError("likelihood_factory musi byt funkce bez argumentu vracejici strategii")
        if isinstance(var_smoothing, bool) or not np.isfinite(var_smoothing) or var_smoothing < 0:
            raise ValueError(
                f"var_smoothing musi byt konecne cislo >= 0, zadano: {var_smoothing!r}")
        self.likelihood_factory = likelihood_factory
        self.var_smoothing = float(var_smoothing)
        self.classes_: np.ndarray | None = None
        self.class_prior_: np.ndarray | None = None
        self.likelihoods_: list[LikelihoodStrategy] = []

    # ------------------------------------------------------------------ #
    #  Trenink                                                           #
    # ------------------------------------------------------------------ #
    def _var_floor(self, x: np.ndarray) -> float:
        """Stabilizacni konstanta ``var_smoothing * max_f var(x_f)`` (PREDVYPLNENO).

        Pricita se ke vsem rozptylum, aby priznak s nulovym rozptylem v nektere
        tride (vsechny vzorky stejne) nevedl k deleni nulou. Meritko se bere
        z nejvetsiho rozptylu priznaku pres VSECHNA trenovaci data -- presne
        jako ``sklearn``.
        """
        return float(self.var_smoothing * np.var(x, axis=0).max())

    def fit(self, x: np.ndarray, y: np.ndarray) -> "GaussianNB":
        """Odhadne ``P(c)`` a pro kazdou tridu nauci vlastni strategii ``p(x | c)`` (UKOL).

        Postup:

        1. ``self.classes_`` = serazene unikatni tridy z ``y``.
        2. ``var_floor = self._var_floor(x)``.
        3. Pro kazdou tridu ``c`` (v poradi ``classes_``):

           a) vyberte jeji vzorky maskou ``x[y == c]``,
           b) apriorni pravdepodobnost = pocet vzorku tridy / pocet vsech vzorku,
           c) vytvorte novou strategii zavolanim ``self.likelihood_factory()``,
              naucte ji na vzorcich tridy (``fit(xc, var_floor)``) a ulozte.

        4. Ulozte ``self.class_prior_`` (np.ndarray tvaru ``(k,)``)
           a ``self.likelihoods_`` (seznam delky ``k``); vratte ``self``.

        Parametry
        ---------
        x : np.ndarray
            Trenovaci priznaky, tvar ``(n, d)``.
        y : np.ndarray
            Trenovaci tridy, tvar ``(n,)``.

        Navratova hodnota
        -----------------
        GaussianNB
            ``self``.
        """
        x = np.asarray(x, dtype=float)
        y = np.asarray(y)
        # assert  Ověřte, že x je matice (ndim == 2)
        # assert  Ověřte, že y má tvar (n,) se stejným počtem vzorků jako x
        raise NotImplementedError(
            "Ukol: doplnte GaussianNB.fit -- apriorni pravdepodobnosti trid a pro kazdou "
            "tridu novou naucenou strategii z self.likelihood_factory."
        )

    # ------------------------------------------------------------------ #
    #  Vybaveni                                                          #
    # ------------------------------------------------------------------ #
    def predict_joint_log_proba(self, x: np.ndarray) -> np.ndarray:
        """Sdruzeny logaritmus ``log P(c) + log p(x | c)`` pro kazdy vzorek a tridu (UKOL).

        Postup:

        1. Pripravte matici ``jll`` tvaru ``(m, k)``.
        2. Sloupec ``i`` = ``log(class_prior_[i]) + likelihoods_[i].log_prob(x)``.
        3. Vratte ``jll``.

        Hodnoty NEJSOU normalizovane (nejde o ``log P(c | x)``) -- chybi
        ``- log p(x)``, ktery je pro vsechny tridy stejny. Pro vyber tridy
        nevadi, pro pravdepodobnosti viz ``predict_proba``.

        Parametry
        ---------
        x : np.ndarray
            Priznaky, tvar ``(m, d)``.

        Navratova hodnota
        -----------------
        np.ndarray
            Tvar ``(m, k)``, sloupce v poradi ``classes_``.
        """
        x = np.asarray(x, dtype=float)
        # assert  Ověřte, že model je natrénovaný (self.classes_ není None)
        # assert  Ověřte, že x je matice (ndim == 2)
        raise NotImplementedError(
            "Ukol: doplnte GaussianNB.predict_joint_log_proba -- log P(c) + log p(x | c) "
            "pro kazdy vzorek a kazdou tridu, matice (m, k)."
        )

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Trida s nejvyssim sdruzenym logaritmem (UKOL).

        Postup: index maxima v kazdem radku ``predict_joint_log_proba(x)``
        (``np.argmax(..., axis=1)``) prevedte na tridu pres ``self.classes_``.

        Parametry
        ---------
        x : np.ndarray
            Priznaky, tvar ``(m, d)``.

        Navratova hodnota
        -----------------
        np.ndarray
            Predikovane tridy, tvar ``(m,)``.
        """
        raise NotImplementedError(
            "Ukol: doplnte GaussianNB.predict -- trida s nejvyssim log P(c) + log p(x | c)."
        )

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        """Aposteriorni pravdepodobnosti ``P(c | x)`` -- normalizace triku log-sum-exp (UKOL).

        ``P(c | x) = exp(jll_c) / sum_j exp(jll_j)``. Primo to spocitat nejde:
        ``jll`` byva napr. ``-800`` a ``exp(-800)`` je v pocitaci 0, takze by
        vyslo ``0 / 0``. Trik: od kazdeho radku nejdriv odectete jeho maximum
        (vysledek se nezmeni, zlomek se jen zkrati ``exp(max)``), pak teprve
        umocnete a vydelte radkovym souctem.

        Postup:

        1. ``jll = predict_joint_log_proba(x)``.
        2. Odectete radkove maximum (``keepdims=True``) -- nejvetsi hodnota
           v kazdem radku je pak 0.
        3. ``np.exp`` a vydelte souctem radku.

        Parametry
        ---------
        x : np.ndarray
            Priznaky, tvar ``(m, d)``.

        Navratova hodnota
        -----------------
        np.ndarray
            Tvar ``(m, k)``, kazdy radek ma soucet 1.
        """
        raise NotImplementedError(
            "Ukol: doplnte GaussianNB.predict_proba -- normalizace sdruzenych logaritmu "
            "na P(c | x) trikem log-sum-exp (odecteni radkoveho maxima)."
        )

    # ------------------------------------------------------------------ #
    #  Parametry ve tvaru sklearn (pro grafy a srovnani)                 #
    # ------------------------------------------------------------------ #
    @property
    def theta_(self) -> np.ndarray:
        """Stredni hodnoty ``mu`` vsech trid, tvar ``(k, d)`` (PREDVYPLNENO, jen Gauss)."""
        return np.vstack([lik.mu_ for lik in self.likelihoods_])

    @property
    def var_(self) -> np.ndarray:
        """Rozptyly vsech trid vcetne ``var_floor``, tvar ``(k, d)`` (PREDVYPLNENO, jen Gauss)."""
        return np.vstack([lik.var_ for lik in self.likelihoods_])

    # ------------------------------------------------------------------ #
    #  Perzistence                                                       #
    # ------------------------------------------------------------------ #
    def save(self, path: str) -> None:
        """Ulozi natrenovany model do ``.npz`` (UKOL).

        Model = naucene parametry. Ulozte (``np.savez``) tyto klice:

        ============== ===================================================
        klic           obsah
        ============== ===================================================
        ``classes``    ``self.classes_``
        ``prior``      ``self.class_prior_``
        ``smoothing``  ``self.var_smoothing``
        ``likelihood`` jmeno strategie (``self.likelihoods_[0].name``)
        ``lik_<key>``  pro kazdy klic ``key`` ze ``state_keys`` strategie:
                       parametry vsech trid poskladane pod sebe
                       (``np.stack`` hodnot ``lik.state_dict()[key]``),
                       pro Gausse tedy ``lik_mu_`` a ``lik_var_`` tvaru ``(k, d)``
        ============== ===================================================

        Nikdy ``pickle`` -- ``.npz`` obsahuje jen pojmenovana pole.

        Parametry
        ---------
        path : str
            Cesta k souboru, musi koncit ``.npz``.
        """
        # assert  Ověřte, že model je natrénovaný (self.classes_ není None)
        # assert  Ověřte, že path končí na .npz
        raise NotImplementedError(
            "Ukol: doplnte GaussianNB.save -- ulozte naucene parametry do .npz "
            "(klice v docstringu)."
        )

    @classmethod
    def load(cls, path: str) -> "GaussianNB":
        """Nacte model ulozeny metodou ``save`` do nove instance (UKOL).

        Postup:

        1. Overte, ze soubor existuje; otevrete ho
           ``with np.load(path, allow_pickle=False) as data:`` a kroky 2-4
           provedte uvnitr bloku ``with`` (soubor se pak sam zavre).
        2. Z ulozeneho jmena sestavte tovarnu: ``name = str(data["likelihood"])``,
           ``factory = lambda: make_likelihood(name)``. Pozor: ``np.load`` vraci
           i skalary jako pole -- bez ``str(...)`` skonci ``make_likelihood``
           chybou ``TypeError: unhashable type``.
        3. Vytvorte ``cls(factory, float(data["smoothing"]))`` a nastavte
           ``classes_`` a ``class_prior_``.
        4. Pro kazdou tridu ``i`` vytvorte strategii z tovarny a nastavte jeji
           parametry ``load_state_dict({key: data[f"lik_{key}"][i] ...})``.
        5. Vratte instanci.

        Parametry
        ---------
        path : str
            Cesta k ``.npz`` souboru.

        Navratova hodnota
        -----------------
        GaussianNB
            Model pripraveny k ``predict`` bez noveho treninku.
        """
        # assert  Ověřte, že soubor path existuje
        raise NotImplementedError(
            "Ukol: doplnte GaussianNB.load -- nactete .npz a sestavte z nej novou instanci "
            "s tovarnou make_likelihood podle ulozeneho jmena."
        )

    def __repr__(self) -> str:
        """Citelny zapis modelu."""
        return f"GaussianNB(var_smoothing={self.var_smoothing:g})"
