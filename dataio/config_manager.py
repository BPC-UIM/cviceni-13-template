"""Typovana sprava konfigurace nad ``config.yaml`` pro cviceni 13 (PREDVYPLNENO).

Zasada: **vse nastavitelne je v ``config.yaml``** -- cesty, parametry dat,
hyperparametry naivniho Bayese, nastaveni srovnavanych modelu i prahy
kontrol; v kodu pipeline nejsou "magicke" konstanty.

Modul definuje dataclassy odpovidajici sekcim ``config.yaml`` (``paths``,
``data``, ``nbc``, ``compare``, ``diagnostics`` a korenovy ``seed``) a dve
funkce: ``load_config`` (naparsuje YAML, sestavi dataclassy, zvaliduje
a vrati) a ``validate_config`` (rozsahove kontroly s ceskymi hlaskami,
ktere jmenuji klic vcetne sekce, napr. ``nbc.var_smoothing``).

K hodnotam se pristupuje pres atributy (napr. ``cfg.nbc.var_smoothing``),
nikdy ne pres klice slovniku -- preklep v atributu odhali editor staticky,
zatimco ``cfg["nbc"]["var_smoothing"]`` spadne az za behu.

Jmeno strategie verohodnosti (``nbc.likelihood``) se v pipeline predava
tovarni funkci ``make_likelihood`` (vzor Strategy + Factory).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import yaml

# Povolena jmena strategii (musi odpovidat registru ``src.make_likelihood``;
# ``dataio`` nesmi importovat ``src``, proto je seznam zopakovan zde).
LIKELIHOOD_NAMES = ("gaussian",)


@dataclass
class PathsConfig:
    """Vystupni slozky (sekce ``paths``), relativne ke koreni repozitare.

    Atributy
    --------
    graphs_dir:
        Slozka pro vystupni grafy (.png).
    models_dir:
        Slozka pro ulozene modely (.npz).
    """

    graphs_dir: str
    models_dir: str


@dataclass
class DataConfig:
    """Parametry dat (sekce ``data``).

    Atributy
    --------
    test_size:
        Podil testovacich vzorku (stratifikovane rozdeleni), z ``(0, 1)``.
    iris_features:
        Presne dva priznaky kosatcu pro 2D cast A (jmena jako v
        ``sklearn.datasets.load_iris().feature_names``).
    """

    test_size: float
    iris_features: list[str]


@dataclass
class NBCConfig:
    """Hyperparametry naivniho Bayese (sekce ``nbc``).

    Atributy
    --------
    likelihood:
        Jmeno strategie ``p(x | c)`` pro ``make_likelihood`` (``gaussian``).
    var_smoothing:
        Podil nejvetsiho rozptylu pricitany ke vsem rozptylum, ``>= 0``.
    """

    likelihood: str
    var_smoothing: float


@dataclass
class CompareConfig:
    """Diskriminativni modely ze ``scikit-learn`` pro srovnani (sekce ``compare``).

    Atributy
    --------
    svm_c:
        Regularizace RBF SVM (``sklearn.svm.SVC``), ``> 0``.
    mlp_hidden:
        Pocty neuronu skrytych vrstev MLP, neprazdny seznam celych cisel ``>= 1``.
    mlp_max_iter:
        Nejvyssi pocet epoch MLP, ``>= 1``.
    """

    svm_c: float
    mlp_hidden: list[int]
    mlp_max_iter: int


@dataclass
class DiagnosticsConfig:
    """Prahy kontrol, ktere pipeline vypisuje (sekce ``diagnostics``).

    Atributy
    --------
    sklearn_tolerance:
        Nejvetsi povoleny rozdil parametru a ``log P(c) + log p(x | c)`` vlastni
        implementace a ``sklearn.naive_bayes.GaussianNB``, ``> 0``.
    load_tolerance:
        Nejvetsi povoleny rozdil ``P(c | x)`` puvodniho a nacteneho modelu, ``> 0``.
    baseline_margin:
        O kolik (absolutne) musi model prekonat accuracy baseline, aby mel
        cenu, z ``[0, 1)``.
    """

    sklearn_tolerance: float
    load_tolerance: float
    baseline_margin: float


@dataclass
class ExperimentConfig:
    """Korenova konfigurace experimentu slozena ze vsech sekci.

    Atributy
    --------
    paths, data, nbc, compare, diagnostics:
        Dilci sekce (viz jednotlive dataclassy).
    seed:
        Spolecny seed rozdeleni dat a srovnavanych modelu, ``>= 0``.
    """

    paths: PathsConfig
    data: DataConfig
    nbc: NBCConfig
    compare: CompareConfig
    diagnostics: DiagnosticsConfig
    seed: int


# --------------------------------------------------------------------------- #
#  Pomocne prevody typu                                                       #
# --------------------------------------------------------------------------- #
def _as_float(name: str, value: Any) -> float:
    """Pomocna funkce: prevede hodnotu na ``float``; bool a necisla vyhodi ``ValueError``.

    Retezec se prijme, jen kdyz je to zapis cisla (YAML cte ``1e-9`` jako retezec).
    """
    if isinstance(value, bool):
        raise ValueError(f"{name} musi byt cislo, zadano: {value!r}")
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            pass
    raise ValueError(f"{name} musi byt cislo, zadano: {value!r}")


def _as_int(name: str, value: Any) -> int:
    """Pomocna funkce: vrati ``int``; ``float``, ``bool`` a retezec vyhodi ``ValueError``."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} musi byt cele cislo, zadano: {value!r}")
    return value


def _as_str(name: str, value: Any) -> str:
    """Pomocna funkce: vrati retezec; cokoli jineho vyhodi ``ValueError``."""
    if not isinstance(value, str):
        raise ValueError(f"{name} musi byt retezec, zadano: {value!r}")
    return value


def _as_list(name: str, value: Any) -> list[Any]:
    """Pomocna funkce: vrati seznam; cokoli jineho vyhodi ``ValueError``."""
    if not isinstance(value, list):
        raise ValueError(f"{name} musi byt seznam, zadano: {value!r}")
    return value


def _get(section: dict[str, Any], section_name: str | None, key: str) -> Any:
    """Pomocna funkce: vrati ``section[key]``; chybejici klic -> ``ValueError``."""
    if key not in section:
        where = f"v sekci {section_name}" if section_name else "v korenu souboru"
        raise ValueError(f"{where} chybi klic '{key}'")
    return section[key]


def _get_section(raw: dict[str, Any], name: str, where: str) -> dict[str, Any]:
    """Pomocna funkce: vrati podsekci ``name``; chybi-li nebo neni slovnik -> ``ValueError``."""
    if name not in raw:
        raise ValueError(f"{where}: chybi sekce '{name}'")
    section = raw[name]
    if not isinstance(section, dict):
        raise ValueError(f"{where}: sekce '{name}' musi obsahovat klice, zadano: {section!r}")
    return section


def load_config(filepath: str = "config.yaml") -> ExperimentConfig:
    """Nacte a zvaliduje konfiguraci z YAML souboru.

    Parametry
    ---------
    filepath:
        Cesta k YAML souboru s konfiguraci.

    Navratova hodnota
    -----------------
    ``ExperimentConfig`` se vsemi sekcemi.

    Vyjimky
    -------
    ``FileNotFoundError``:
        Pokud soubor neexistuje.
    ``ValueError``:
        Pokud YAML nelze naparsovat, chybi sekce/klic, klic ma spatny typ,
        nebo hodnota nesplnuje kontroly ve ``validate_config``.
    """
    try:
        with open(filepath, "r", encoding="utf-8") as handle:
            raw: Any = yaml.safe_load(handle)
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"Konfiguracni soubor '{filepath}' neexistuje (spoustejte skript z korene repozitare)"
        ) from exc
    except yaml.YAMLError as exc:
        mark = getattr(exc, "problem_mark", None)
        line = f" na radku {mark.line + 1}" if mark is not None else ""
        problem = getattr(exc, "problem", None) or str(exc)
        raise ValueError(
            f"{filepath} neni platny YAML{line}: {problem}. "
            "Pozor, v odsazeni nesmi byt tabulatory, jen mezery."
        ) from exc
    except UnicodeDecodeError as exc:
        raise ValueError(f"{filepath} nelze precist jako text UTF-8: {exc.reason}") from exc

    if not isinstance(raw, dict):
        raise ValueError(
            f"{filepath} nema ocekavanou strukturu: koren musi obsahovat sekce "
            f"paths, data, nbc, compare, diagnostics a klic seed (nacteno: {raw!r})"
        )

    paths = _get_section(raw, "paths", filepath)
    data = _get_section(raw, "data", filepath)
    nbc = _get_section(raw, "nbc", filepath)
    compare = _get_section(raw, "compare", filepath)
    diag = _get_section(raw, "diagnostics", filepath)

    features = _as_list("data.iris_features", _get(data, "data", "iris_features"))
    hidden = _as_list("compare.mlp_hidden", _get(compare, "compare", "mlp_hidden"))

    cfg = ExperimentConfig(
        paths=PathsConfig(
            **{k: _as_str(f"paths.{k}", _get(paths, "paths", k))
               for k in ("graphs_dir", "models_dir")}
        ),
        data=DataConfig(
            test_size=_as_float("data.test_size", _get(data, "data", "test_size")),
            iris_features=[_as_str(f"data.iris_features[{i}]", f)
                           for i, f in enumerate(features)],
        ),
        nbc=NBCConfig(
            likelihood=_as_str("nbc.likelihood", _get(nbc, "nbc", "likelihood")),
            var_smoothing=_as_float("nbc.var_smoothing", _get(nbc, "nbc", "var_smoothing")),
        ),
        compare=CompareConfig(
            svm_c=_as_float("compare.svm_c", _get(compare, "compare", "svm_c")),
            mlp_hidden=[_as_int(f"compare.mlp_hidden[{i}]", h) for i, h in enumerate(hidden)],
            mlp_max_iter=_as_int("compare.mlp_max_iter",
                                 _get(compare, "compare", "mlp_max_iter")),
        ),
        diagnostics=DiagnosticsConfig(
            **{k: _as_float(f"diagnostics.{k}", _get(diag, "diagnostics", k))
               for k in ("sklearn_tolerance", "load_tolerance", "baseline_margin")}
        ),
        seed=_as_int("seed", _get(raw, None, "seed")),
    )
    validate_config(cfg)
    return cfg


def _check_positive(name: str, value: float) -> None:
    """Pomocna funkce: hodnota musi byt konecne cislo ``> 0``."""
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} musi byt konecne cislo > 0, zadano: {value}")


def _check_non_negative(name: str, value: float) -> None:
    """Pomocna funkce: hodnota musi byt konecne cislo ``>= 0``."""
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} musi byt konecne cislo >= 0, zadano: {value}")


def validate_config(cfg: ExperimentConfig) -> None:
    """Zkontroluje rozsahy hodnot v konfiguraci.

    Pri poruseni nektere podminky vyhodi ``ValueError`` s ceskou hlaskou,
    ktera jmenuje klic vcetne sekce a zadanou hodnotu. Kontroluje se:

    - ``paths.*`` neprazdne retezce
    - ``0 < data.test_size < 1``; ``data.iris_features`` presne dva ruzne priznaky
      (zda existuji, overi az loader -- ``[CHYBA DAT]``)
    - ``nbc.likelihood`` z ``LIKELIHOOD_NAMES``, ``nbc.var_smoothing >= 0``
    - ``compare.svm_c > 0``, ``compare.mlp_hidden`` neprazdny seznam celych
      cisel ``>= 1``, ``compare.mlp_max_iter >= 1``
    - ``diagnostics.sklearn_tolerance > 0``, ``diagnostics.load_tolerance > 0``,
      ``0 <= diagnostics.baseline_margin < 1``
    - ``seed`` cele cislo ``>= 0``

    Navratova hodnota je ``None`` -- funkce pouze validuje.
    """
    for key in ("graphs_dir", "models_dir"):
        value = getattr(cfg.paths, key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"paths.{key} musi byt neprazdny retezec, zadano: {value!r}")

    if not 0.0 < cfg.data.test_size < 1.0:
        raise ValueError(f"data.test_size musi lezet v intervalu (0, 1), zadano: "
                         f"{cfg.data.test_size}")
    features = cfg.data.iris_features
    if len(features) != 2 or len(set(features)) != 2:
        raise ValueError("data.iris_features musi obsahovat presne dva ruzne priznaky "
                         f"(2D cast A), zadano: {features!r}")

    if cfg.nbc.likelihood not in LIKELIHOOD_NAMES:
        raise ValueError(f"nbc.likelihood musi byt jedno z {', '.join(LIKELIHOOD_NAMES)}, "
                         f"zadano: {cfg.nbc.likelihood!r}")
    _check_non_negative("nbc.var_smoothing", cfg.nbc.var_smoothing)

    _check_positive("compare.svm_c", cfg.compare.svm_c)
    hidden = cfg.compare.mlp_hidden
    if len(hidden) == 0 or any(isinstance(h, bool) or not isinstance(h, int) or h < 1
                               for h in hidden):
        raise ValueError("compare.mlp_hidden musi byt neprazdny seznam celych cisel >= 1, "
                         f"zadano: {hidden!r}")
    it = cfg.compare.mlp_max_iter
    if isinstance(it, bool) or not isinstance(it, int) or it < 1:
        raise ValueError(f"compare.mlp_max_iter musi byt cele cislo >= 1, zadano: {it!r}")

    _check_positive("diagnostics.sklearn_tolerance", cfg.diagnostics.sklearn_tolerance)
    _check_positive("diagnostics.load_tolerance", cfg.diagnostics.load_tolerance)
    margin = cfg.diagnostics.baseline_margin
    if not math.isfinite(margin) or not 0.0 <= margin < 1.0:
        raise ValueError(f"diagnostics.baseline_margin musi lezet v intervalu [0, 1), "
                         f"zadano: {margin}")

    if isinstance(cfg.seed, bool) or not isinstance(cfg.seed, int) or cfg.seed < 0:
        raise ValueError(f"seed musi byt cele cislo >= 0, zadano: {cfg.seed!r}")
