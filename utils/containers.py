"""Prepravky na vysledky fazi pipeline (PREDVYPLNENO).

Jde o orchestraci pipeline ``cviceni_13.py``, kterou student neupravuje.
Prepravky jen drzi data, ktera si faze predavaji (rozdelena data, vysledek
porovnani se ``sklearn``, radek srovnani modelu). Lezi mimo ``src/``
a ``dataio/``; smer zavislosti je ``utils`` -> ``src``, ``dataio`` (nikdy naopak).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class SplitData:
    """Stratifikovane rozdelena data jedne ulohy (bez skalovani)."""

    x_train: np.ndarray            # (n_train, d)
    x_test: np.ndarray             # (n_test, d)
    y_train: np.ndarray            # (n_train,), tridy 0 .. k-1
    y_test: np.ndarray             # (n_test,)
    feature_names: list[str]       # popisky priznaku (osy grafu)
    class_names: list[str]         # popisky trid (legendy, matice zamen)
    name: str                      # jmeno ulohy do vypisu


@dataclass
class SklearnAgreement:
    """Rozdily vlastniho naivniho Bayese a ``sklearn.naive_bayes.GaussianNB``."""

    prior: float                   # max |class_prior_ - sklearn|
    theta: float                   # max |theta_ - sklearn|
    var: float                     # max |var_ - sklearn|
    joint_log: float               # max |predict_joint_log_proba - sklearn| na testu
    prediction_match: float        # podil testovacich vzorku se stejnou predikci

    @property
    def params(self) -> float:
        """Nejvetsi rozdil naucenych parametru (prior, theta, var)."""
        return max(self.prior, self.theta, self.var)


@dataclass
class ComparisonRow:
    """Jeden model ve srovnani (faze B3); ``None`` = model nebylo mozne vyhodnotit."""

    name: str
    acc_train: float | None
    acc_test: float | None
    note: str = ""                 # duvod, proc chybi vysledek (napr. "NENI HOTOVO")
