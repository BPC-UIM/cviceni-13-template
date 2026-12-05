"""Spolecne rozhrani klasifikatoru kurzu: ``fit`` / ``predict`` / ``score`` (PREDVYPLNENO).

Vsechny klasifikatory tohoto cviceni -- vlastni naivni Bayes (``GaussianNB``),
trivialni baseline (``MajorityClassBaseline``) i obalene modely ze
``scikit-learn`` (``utils.SklearnClassifier``) -- dedi od ``BaseClassifier``.
Diky tomu se srovnani vsech modelu provede jedinou smyckou: smycka zna jen
rozhrani, ne konkretni tridu.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class BaseClassifier(ABC):
    """Abstraktni klasifikator: ``fit`` se uci z dat, ``predict`` vraci tridy (PREDVYPLNENO).

    Podtridy implementuji ``fit`` a ``predict``; ``score`` je spolecne
    a pocita podil spravne zarazenych vzorku (accuracy).
    """

    @abstractmethod
    def fit(self, x: np.ndarray, y: np.ndarray) -> "BaseClassifier":
        """Nauci model z trenovacich dat.

        Parametry
        ---------
        x : np.ndarray
            Priznaky, tvar ``(n, d)``, radek = jeden vzorek.
        y : np.ndarray
            Tridy vzorku, tvar ``(n,)``.

        Navratova hodnota
        -----------------
        BaseClassifier
            ``self`` (umoznuje zapis ``model.fit(x, y).predict(x)``).
        """

    @abstractmethod
    def predict(self, x: np.ndarray) -> np.ndarray:
        """Predikuje tridy novych vzorku.

        Parametry
        ---------
        x : np.ndarray
            Priznaky, tvar ``(m, d)``.

        Navratova hodnota
        -----------------
        np.ndarray
            Predikovane tridy, tvar ``(m,)``.
        """

    def score(self, x: np.ndarray, y: np.ndarray) -> float:
        """Accuracy = podil vzorku, jejichz predikce se shoduje se skutecnou tridou.

        Parametry
        ---------
        x : np.ndarray
            Priznaky, tvar ``(m, d)``.
        y : np.ndarray
            Skutecne tridy, tvar ``(m,)``.

        Navratova hodnota
        -----------------
        float
            Cislo z intervalu ``[0, 1]``.
        """
        return float(np.mean(self.predict(x) == np.asarray(y)))
