"""Adapter: libovolny klasifikator ``scikit-learn`` s rozhranim ``BaseClassifier`` (PREDVYPLNENO).

Vzor Adapter "prelozi" cizi rozhrani na nase. Odhadovace ze ``sklearn``
maji take ``fit``/``predict``, ale nededi od ``BaseClassifier`` a potrebuji
skalovani priznaku. Adapter je obali tak, aby se ve srovnani (faze B3)
choval stejne jako vlastni ``GaussianNB`` -- srovnavaci smycka pak nemusi
rozlisovat, odkud model pochazi.

Proc skalovani: SVM s RBF jadrem pocita vzdalenosti bodu a MLP gradientni
sestup; priznak s rozsahem v tisicich (plocha jadra) by prehlusil priznak
v setinach (hladkost). Naivni Bayes skalovani nepotrebuje -- kazdy priznak
ma vlastni ``mu`` a ``var``. Skaler se uci JEN z trenovacich dat (jinak by
informace z testu "prosakla" do treninku).

Jde o orchestraci pipeline (srovnani modelu), proto lezi v ``utils/``.
"""

from __future__ import annotations

import numpy as np
from sklearn.base import ClassifierMixin, clone
from sklearn.preprocessing import StandardScaler

from src import BaseClassifier


class SklearnClassifier(BaseClassifier):
    """Obal odhadovace ``scikit-learn`` na ``BaseClassifier``, volitelne se standardizaci.

    Atributy
    --------
    estimator :
        Neuceny odhadovac (pri ``fit`` se klonuje, puvodni zustane nedotceny).
    scale : bool
        Zda pred modelem standardizovat priznaky (``StandardScaler``).
    """

    def __init__(self, estimator: ClassifierMixin, scale: bool = True) -> None:
        """Ulozi odhadovac a volbu skalovani.

        Parametry
        ---------
        estimator : ClassifierMixin
            Napr. ``SVC(kernel="rbf")`` nebo ``MLPClassifier(...)``.
        scale : bool, optional
            Standardizovat priznaky statistikami z treninku (vychozi ``True``).
        """
        self.estimator = estimator
        self.scale = scale
        self.model_: ClassifierMixin | None = None
        self.scaler_: StandardScaler | None = None

    def fit(self, x: np.ndarray, y: np.ndarray) -> "SklearnClassifier":
        """Nauci skaler (je-li zapnut) a odhadovac na trenovacich datech."""
        self.scaler_ = StandardScaler().fit(x) if self.scale else None
        self.model_ = clone(self.estimator).fit(self._transform(x), y)
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Predikuje tridy; priznaky skaluje statistikami z treninku."""
        if self.model_ is None:
            raise RuntimeError("SklearnClassifier neni natrenovany (zavolejte fit)")
        return self.model_.predict(self._transform(x))

    def _transform(self, x: np.ndarray) -> np.ndarray:
        """Standardizace (je-li zapnuta)."""
        return self.scaler_.transform(x) if self.scaler_ is not None else x

    def __repr__(self) -> str:
        """Citelny zapis adapteru."""
        return f"SklearnClassifier({self.estimator!r}, scale={self.scale})"
