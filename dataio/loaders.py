"""Datove sady cviceni 13 a jejich stratifikovane rozdeleni (PREDVYPLNENO).

* **Iris (2D)** -- kosatce, tri tridy (setosa, versicolor, virginica), dva
  zvolene priznaky. Ve 2D lze vykreslit Gaussovy krivky, elipsy i krajinu
  aposteriornich pravdepodobnosti -- slouzi k budovani intuice (cast A).
* **Breast Cancer Wisconsin** -- 569 vzorku, 30 spojitych priznaku
  odvozenych z obrazu bunecnych jader, binarni cil (cast B).

Obe sady jsou soucasti ``scikit-learn``, nic se nestahuje. Priznaky se
NESTANDARDIZUJI: naivni Bayes odhaduje stredni hodnotu a rozptyl kazdeho
priznaku zvlast, takze na meritku nezalezi. Skalovani potrebuji az
diskriminativni modely ve srovnani -- to dela jejich adapter
(``utils.SklearnClassifier``).
"""

from __future__ import annotations

import numpy as np
from sklearn import datasets
from sklearn.model_selection import train_test_split


def load_iris_2d(features: list[str]) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    """Kosatce se dvema zvolenymi priznaky.

    Parametry
    ---------
    features : list[str]
        Jmena dvou priznaku tak, jak je uvadi ``load_iris().feature_names``
        (napr. ``"petal length (cm)"``).

    Navratova hodnota
    -----------------
    tuple
        ``(x, y, feature_names, class_names)`` -- ``x`` tvaru ``(150, 2)``,
        ``y`` s tridami ``0, 1, 2``, jmena priznaku a trid.

    Vyjimky
    -------
    ``ValueError``:
        Pokud nektery priznak v sade neexistuje (hlaska vyjmenuje povolene).
    """
    iris = datasets.load_iris()
    names = list(iris.feature_names)
    unknown = [f for f in features if f not in names]
    if unknown:
        raise ValueError(f"neznamy priznak kosatcu {unknown}; povolene: {', '.join(names)}")
    idx = [names.index(f) for f in features]
    return iris.data[:, idx].astype(float), iris.target.copy(), list(features), \
        list(iris.target_names)


def load_breast_cancer() -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    """Breast Cancer Wisconsin -- 30 priznaku, tridy ``0`` = maligni, ``1`` = benigni.

    Navratova hodnota
    -----------------
    tuple
        ``(x, y, feature_names, class_names)`` -- ``x`` tvaru ``(569, 30)``.
    """
    data = datasets.load_breast_cancer()
    return data.data.astype(float), data.target.copy(), list(data.feature_names), \
        ["maligni", "benigni"]


def split_stratified(x: np.ndarray, y: np.ndarray, test_size: float,
                     seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Stratifikovane rozdeleni na trenovaci a testovaci cast.

    Stratifikace zachova pomer trid v obou castech -- u malych a nevyvazenych
    sad by jinak mohla napr. testovaci cast obsahovat neumerne malo
    malignich nadoru.

    Parametry
    ---------
    x : np.ndarray
        Priznaky, tvar ``(n, d)``.
    y : np.ndarray
        Tridy, tvar ``(n,)``.
    test_size : float
        Podil testovacich vzorku z ``(0, 1)``.
    seed : int
        Seed nahodneho rozdeleni.

    Navratova hodnota
    -----------------
    tuple
        ``(x_train, x_test, y_train, y_test)``.
    """
    if not 0.0 < test_size < 1.0:
        raise ValueError(f"test_size musi lezet v intervalu (0, 1), zadano: {test_size}")
    x_tr, x_te, y_tr, y_te = train_test_split(
        x, y, test_size=test_size, random_state=seed, stratify=y
    )
    return x_tr, x_te, y_tr, y_te
