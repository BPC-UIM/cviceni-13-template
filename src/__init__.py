"""Verejne API balicku ``src`` pro cviceni 13 (naivni Bayesuv klasifikator v NumPy).

Obsahuje:

* ``BaseClassifier`` -- spolecne rozhrani ``fit`` / ``predict`` / ``score`` (predvyplneno).
* ``LikelihoodStrategy`` -- rozhrani tridne podminenych rozdeleni ``p(x | c)``
  vcetne ``state_dict`` / ``load_state_dict`` (predvyplneno).
* ``GaussianLikelihood`` -- diagonalni Gauss: ``fit`` a ``log_prob`` (UKOL).
* ``make_likelihood`` -- tovarni funkce strategii podle jmena z ``config.yaml`` (UKOL).
* ``GaussianNB`` -- naivni Bayes: ``fit``, ``predict_joint_log_proba``, ``predict``,
  ``predict_proba``, ``save`` a ``load`` (UKOL); konstruktor, ``_var_floor``,
  ``theta_`` a ``var_`` (predvyplneno).
* ``MajorityClassBaseline`` -- trivialni baseline vetsinove tridy (UKOL).
* ``accuracy`` / ``confusion_matrix`` -- metriky klasifikace v NumPy (UKOL).

**Tento soubor neupravujte.**
"""

from __future__ import annotations

from src.base import BaseClassifier
from src.baseline import MajorityClassBaseline
from src.gaussian_nb import GaussianNB
from src.likelihood import GaussianLikelihood, LikelihoodStrategy, make_likelihood
from src.metrics import accuracy, confusion_matrix

__all__ = [
    "BaseClassifier",
    "LikelihoodStrategy",
    "GaussianLikelihood",
    "make_likelihood",
    "GaussianNB",
    "MajorityClassBaseline",
    "accuracy",
    "confusion_matrix",
]
