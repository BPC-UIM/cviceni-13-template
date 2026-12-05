"""Spolecne kroky experimentu -- sestaveni modelu, kontroly a srovnani (PREDVYPLNENO).

Jde o orchestraci pipeline ``cviceni_13.py``: sestaveni naivniho Bayese
z konfigurace (dependency injection tovarny strategii), porovnani vlastni
implementace se ``sklearn`` jako referencnim orakulem a srovnavaci smycka
pres vsechny modely s rozhranim ``BaseClassifier``. Student tento modul
neupravuje.
"""

from __future__ import annotations

import warnings
from functools import partial

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.naive_bayes import GaussianNB as SklearnGaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC

from dataio import CompareConfig, NBCConfig, split_stratified
from src import BaseClassifier, GaussianNB, MajorityClassBaseline, make_likelihood
from utils.adapter import SklearnClassifier
from utils.containers import ComparisonRow, SklearnAgreement, SplitData


def split_dataset(x: np.ndarray, y: np.ndarray, feature_names: list[str],
                  class_names: list[str], name: str, test_size: float,
                  seed: int) -> SplitData:
    """Stratifikovane rozdeleni dat do prepravky ``SplitData``.

    Parametry
    ---------
    x, y : np.ndarray
        Priznaky ``(n, d)`` a tridy ``(n,)``.
    feature_names, class_names : list[str]
        Popisky priznaku a trid.
    name : str
        Jmeno ulohy.
    test_size : float
        Podil testovacich vzorku.
    seed : int
        Seed rozdeleni.

    Navratova hodnota
    -----------------
    SplitData
    """
    x_tr, x_te, y_tr, y_te = split_stratified(x, y, test_size, seed)
    return SplitData(x_tr, x_te, y_tr, y_te, list(feature_names), list(class_names), name)


def build_nbc(cfg: NBCConfig) -> GaussianNB:
    """Naivni Bayes z konfigurace: tovarna strategii se sestavi zde a preda se hotova.

    ``partial(make_likelihood, cfg.likelihood)`` je funkce bez argumentu,
    ktera pri kazdem zavolani vrati novou strategii; ``GaussianNB`` ji
    zavola jednou pro kazdou tridu (dependency injection).

    Parametry
    ---------
    cfg : NBCConfig
        Sekce ``nbc`` z ``config.yaml``.

    Navratova hodnota
    -----------------
    GaussianNB
        Nenatrenovany model.
    """
    return GaussianNB(partial(make_likelihood, cfg.likelihood), cfg.var_smoothing)


def compare_with_sklearn(model: GaussianNB, data: SplitData) -> SklearnAgreement:
    """Porovna natrenovany vlastni model se ``sklearn.naive_bayes.GaussianNB`` (orakulum).

    Referencni model se nauci na tychz trenovacich datech se stejnym
    ``var_smoothing``; porovnavaji se naucene parametry, sdruzene logaritmy
    a predikce na testovacich datech.

    Parametry
    ---------
    model : GaussianNB
        Natrenovany vlastni model.
    data : SplitData
        Data, na kterych byl model natrenovan.

    Navratova hodnota
    -----------------
    SklearnAgreement
    """
    ref = SklearnGaussianNB(var_smoothing=model.var_smoothing).fit(data.x_train, data.y_train)
    return SklearnAgreement(
        prior=float(np.abs(model.class_prior_ - ref.class_prior_).max()),
        theta=float(np.abs(model.theta_ - ref.theta_).max()),
        var=float(np.abs(model.var_ - ref.var_).max()),
        joint_log=float(np.abs(model.predict_joint_log_proba(data.x_test)
                               - ref.predict_joint_log_proba(data.x_test)).max()),
        prediction_match=float(np.mean(model.predict(data.x_test)
                                       == ref.predict(data.x_test))),
    )


def count_underflow(joint_log: np.ndarray) -> tuple[int, float]:
    """Kolik hodnot ``P(c) p(x | c)`` by pri primem nasobeni hustot podteklo na 0.

    Parametry
    ---------
    joint_log : np.ndarray
        ``log P(c) + log p(x | c)``, tvar ``(m, k)``.

    Navratova hodnota
    -----------------
    tuple[int, float]
        Pocet prvku, pro ktere ``exp(joint_log) == 0.0`` ve ``float64``,
        a nejmensi hodnota ``joint_log``.
    """
    with np.errstate(under="ignore"):
        n_zero = int(np.sum(np.exp(joint_log) == 0.0))
    return n_zero, float(joint_log.min())


def build_comparison_models(nbc: NBCConfig, compare: CompareConfig,
                            seed: int) -> dict[str, BaseClassifier]:
    """Vsechny modely srovnani (faze B3) se spolecnym rozhranim ``BaseClassifier``.

    Parametry
    ---------
    nbc : NBCConfig
        Sekce ``nbc``.
    compare : CompareConfig
        Sekce ``compare``.
    seed : int
        ``random_state`` modelu ze ``sklearn``.

    Navratova hodnota
    -----------------
    dict[str, BaseClassifier]
        Jmeno modelu -> nenatrenovany model (poradi = poradi ve vypisu).
    """
    hidden = tuple(compare.mlp_hidden)
    return {
        "baseline (vetsina)": MajorityClassBaseline(),
        "naivni Bayes (NumPy)": build_nbc(nbc),
        f"SVM RBF (C={compare.svm_c:g})": SklearnClassifier(
            SVC(kernel="rbf", C=compare.svm_c, random_state=seed)),
        f"MLP {list(hidden)}": SklearnClassifier(
            MLPClassifier(hidden, max_iter=compare.mlp_max_iter, random_state=seed)),
    }


def compare_models(models: dict[str, BaseClassifier], data: SplitData) -> list[ComparisonRow]:
    """Jedna smycka pres vsechny modely: ``fit`` na treninku, ``score`` na treninku i testu.

    Nedokonceny model (``NotImplementedError``) srovnani nezastavi: jeho
    radek dostane poznamku a ostatni modely se vyhodnoti.

    Parametry
    ---------
    models : dict[str, BaseClassifier]
        Jmeno -> model.
    data : SplitData
        Trenovaci a testovaci data.

    Navratova hodnota
    -----------------
    list[ComparisonRow]
    """
    rows = []
    for name, model in models.items():
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                model.fit(data.x_train, data.y_train)
            rows.append(ComparisonRow(name, model.score(data.x_train, data.y_train),
                                      model.score(data.x_test, data.y_test)))
        except NotImplementedError as exc:
            rows.append(ComparisonRow(name, None, None, f"NENI HOTOVO -- {exc}"))
    return rows
