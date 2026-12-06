"""Metriky klasifikace v NumPy: accuracy a matice zamen pro libovolny pocet trid.

Matice zamen ``cm`` ma radky = skutecne tridy a sloupce = predikovane tridy
(stejna konvence jako ``sklearn.metrics.confusion_matrix``)::

                    predikce
                    c_0   c_1   c_2
    skutecnost c_0 [ 10     0     0 ]
               c_1 [  0     9     1 ]
               c_2 [  0     2     8 ]

Na diagonale jsou spravne zarazene vzorky, mimo ni zameny. Pro dve tridy
s pozitivni tridou na druhem miste je to ``[[TN, FP], [FN, TP]]`` (jako v cv06).
V breast cancer je ale pozitivni trida (maligni) tridou 0, tedy na PRVNIM
miste, a matice ma tvar ``[[TP, FN], [FP, TN]]``: vyznam bunky urcuje
poradi trid v ``labels``.
"""

from __future__ import annotations

import numpy as np


def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Podil spravne zarazenych vzorku (UKOL).

    Parametry
    ---------
    y_true : np.ndarray
        Skutecne tridy, tvar ``(n,)``.
    y_pred : np.ndarray
        Predikovane tridy, tvar ``(n,)``.

    Navratova hodnota
    -----------------
    float
        Cislo z ``[0, 1]`` (python ``float``, ne ``np.float64``).
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    # assert  Ověřte, že y_true a y_pred mají stejný tvar
    # assert  Ověřte, že pole nejsou prázdná
    raise NotImplementedError(
        "Ukol: doplnte accuracy -- podil vzorku, u kterych se predikce shoduje se skutecnosti."
    )


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray,
                     labels: np.ndarray | None = None) -> np.ndarray:
    """Matice zamen ``cm`` (UKOL).

    ``cm[i, j]`` = pocet vzorku tridy ``labels[i]`` predikovanych jako ``labels[j]``.

    Tridy nemusi byt cisla ``0 .. k-1`` (mohou to byt napr. ``-1/+1`` nebo
    retezce) -- proto se radky a sloupce indexuji POZICI tridy v ``labels``.

    Postup:

    1. Neni-li ``labels`` zadano, pouzijte serazene unikatni tridy z obou poli
       dohromady (``np.unique(np.concatenate(...))``).
    2. Pripravte nulovou matici ``(k, k)`` typu ``int``.
    3. Pro kazdou dvojici (skutecna, predikovana) najdete pozice obou trid
       v ``labels`` a prictete 1 do prislusne bunky.

    Parametry
    ---------
    y_true : np.ndarray
        Skutecne tridy, tvar ``(n,)``.
    y_pred : np.ndarray
        Predikovane tridy, tvar ``(n,)``.
    labels : np.ndarray | None, optional
        Poradi trid v radcich a sloupcich.

    Navratova hodnota
    -----------------
    np.ndarray
        Matice tvaru ``(k, k)`` typu ``int``; soucet vsech prvku je ``n``.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    # assert  Ověřte, že y_true a y_pred mají stejný tvar
    raise NotImplementedError(
        "Ukol: doplnte confusion_matrix -- matice (k, k), radky = skutecne tridy, "
        "sloupce = predikovane, poradi trid podle labels."
    )
