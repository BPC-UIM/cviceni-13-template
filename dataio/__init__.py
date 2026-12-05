"""Verejne API balicku ``dataio`` pro cviceni 13.

Datove sady (kosatce ve 2D a breast cancer), stratifikovane rozdeleni,
typovana konfigurace a vykreslovani.

Verejne API
-----------
- ``load_iris_2d`` -- kosatce, tri tridy, dva priznaky z ``config.yaml``
- ``load_breast_cancer`` -- realna uloha, 30 priznaku (``0`` = maligni, ``1`` = benigni)
- ``split_stratified`` -- stratifikovane rozdeleni na trenink a test (bez skalovani)
- ``load_config`` / ``validate_config`` -- typovana konfigurace nad ``config.yaml``
- ``PathsConfig`` / ``DataConfig`` / ``NBCConfig`` / ``CompareConfig`` /
  ``DiagnosticsConfig`` / ``ExperimentConfig`` -- dataclassy konfigurace
- ``LIKELIHOOD_NAMES`` -- povolena jmena strategii verohodnosti
- ``plot_class_histograms`` -- histogramy priznaku po tridach (+ Gaussovy krivky modelu)
- ``plot_posterior_map`` -- 2D mapa ``P(c | x)``, hranice trid a elipsy Gaussu
- ``plot_density_landscape_3d`` -- 3D krajina ``P(c) p(x | c)`` linearne i v logaritmu
- ``plot_confusion_matrix`` -- matice zamen jako heatmapa
- ``plot_model_comparison`` -- srovnani accuracy modelu

Cely balicek ``dataio/`` je v tomto cviceni **predvyplneny** -- zadny
studentsky ukol, zadny ``NotImplementedError``.

**Tento soubor neupravujte.**
"""

from __future__ import annotations

from dataio.config_manager import (
    LIKELIHOOD_NAMES,
    CompareConfig,
    DataConfig,
    DiagnosticsConfig,
    ExperimentConfig,
    NBCConfig,
    PathsConfig,
    load_config,
    validate_config,
)
from dataio.loaders import load_breast_cancer, load_iris_2d, split_stratified
from dataio.plotting import (
    plot_class_histograms,
    plot_confusion_matrix,
    plot_density_landscape_3d,
    plot_model_comparison,
    plot_posterior_map,
)

__all__ = [
    "load_iris_2d",
    "load_breast_cancer",
    "split_stratified",
    "load_config",
    "validate_config",
    "LIKELIHOOD_NAMES",
    "PathsConfig",
    "DataConfig",
    "NBCConfig",
    "CompareConfig",
    "DiagnosticsConfig",
    "ExperimentConfig",
    "plot_class_histograms",
    "plot_posterior_map",
    "plot_density_landscape_3d",
    "plot_confusion_matrix",
    "plot_model_comparison",
]
