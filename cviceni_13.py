# -*- coding: utf-8 -*-

"""
Created on 02. 12. 2026 at 10:00:00

Author: Richard Redina
Email: 195715@vut.cz
Affiliation:
         International Clinical Research Center, Brno
         Brno University of Technology, Brno
GitHub: RicRedi

(._.)
 <|>
_/|_

Description:
    Vstupni bod cviceni 13 (naivni Bayesuv klasifikator v NumPy).
    Pipeline ma dve casti a sedm fazi.

    Cast A -- kosatce ve 2D (vizualizace modelu):
      A1. data: dva priznaky, tri tridy, histogramy priznaku po tridach,
      A2. trenink: apriorni pravdepodobnosti, mu a var kazde tridy, kontrola
          proti sklearn, histogramy s naucenymi Gaussovymi krivkami,
      A3. vybaveni: predikce, P(c | x), accuracy a matice zamen, 2D mapa
          aposteriornich pravdepodobnosti s elipsami a 3D graf
          max_c P(c) p(x | c) (linearne i v logaritmu),
      A4. ulozeni modelu do models/ (.npz) a kontrolni nacteni.

    Cast B -- breast cancer (30 priznaku):
      B1. naivni Bayes na vsech priznacich: accuracy, matice zamen, kontrola
          proti sklearn a duvod vypoctu v logaritmech (podteceni),
      B2. baseline vetsinove tridy jako referencni uroven accuracy,
      B3. srovnani s diskriminativnimi modely (SVM, MLP ze sklearn) jedinou
          smyckou pres spolecne rozhrani BaseClassifier.

    Vse nastavitelne (cesty, priznaky kosatcu, podil testu, var_smoothing,
    strategie verohodnosti, srovnavane modely, prahy kontrol) je
    v config.yaml; tento soubor neobsahuje zadne konstanty. Pomocny kod
    pipeline (hlasky, prepravky, adapter sklearn, sestaveni modelu, srovnani)
    je v balicku utils/.

    Cela pipeline je predvyplnena. Studentske ukoly jsou v src/likelihood.py,
    src/gaussian_nb.py, src/baseline.py a src/metrics.py -- viz README,
    Pokyny k vypracovani.

    Repozitar bezi v kazdem stavu. Dokud nejsou ukoly hotove, faze se
    zastavi hlaskou [NENI HOTOVO] Ukol: ... a pipeline pokracuje dal;
    faze zavisla na neuspesne fazi se ohlasi jako [PRESKOCENO]. Jina
    vyjimka z faze je [CHYBA IMPLEMENTACE], chyba pri priprave dat
    [CHYBA DAT]. Pipeline nikdy nekonci nezpracovanym tracebackem.
================================================================================
"""

from __future__ import annotations

import os
import sys

import numpy as np

# --- Import guard: srozumitelna hlaska misto holeho ImportError ----------------
try:
    from dataio import (
        ExperimentConfig,
        load_breast_cancer,
        load_config,
        load_iris_2d,
        plot_class_histograms,
        plot_confusion_matrix,
        plot_density_landscape_3d,
        plot_model_comparison,
        plot_posterior_map,
    )
    from src import GaussianNB, MajorityClassBaseline, accuracy, confusion_matrix
    from utils import (
        SplitData,
        banner,
        build_comparison_models,
        build_nbc,
        compare_models,
        compare_with_sklearn,
        count_underflow,
        report_check,
        report_data_error,
        report_implementation_error,
        report_not_done,
        report_skipped,
        split_dataset,
    )
except ImportError as exc:  # pragma: no cover - jen ochranna hlaska
    print(f"[CHYBA IMPORTU] Nepodarilo se nacist moduly projektu: {exc}")
    print("Zkontrolujte, ze spoustite skript z korene repozitare a mate "
          "nainstalovane zavislosti (pip install -r requirements.txt).")
    sys.exit(1)


# ============================================================================ #
#  Cast A: kosatce ve 2D                                                       #
# ============================================================================ #
def phase_a1_data(cfg: ExperimentConfig) -> SplitData | None:
    """Faze A1 -- kosatce: dva priznaky, rozdeleni a histogramy priznaku po tridach.

    Parametry
    ---------
    cfg : ExperimentConfig
        Konfigurace experimentu.

    Navratova hodnota
    -----------------
    SplitData | None
        Rozdelena data, nebo ``None``, pokud je nelze pripravit.
    """
    banner("Faze A1: Kosatce ve 2D -- data a histogramy priznaku po tridach")
    try:
        x, y, features, classes = load_iris_2d(cfg.data.iris_features)
        data = split_dataset(x, y, features, classes, "iris", cfg.data.test_size, cfg.seed)
    except Exception as exc:
        report_data_error(exc)
        print("  -> Zkontrolujte data.iris_features v config.yaml; cast A se preskoci.")
        return None
    print(f"  priznaky: {', '.join(features)}")
    print(f"  data: trenink {data.x_train.shape}, test {data.x_test.shape}")
    for i, name in enumerate(classes):
        print(f"    {name:12s} trenink {int(np.sum(data.y_train == i)):3d}, "
              f"test {int(np.sum(data.y_test == i)):3d}")
    hist_png = os.path.join(cfg.paths.graphs_dir, "a1_histogramy.png")
    plot_class_histograms(data.x_train, data.y_train, features, classes, hist_png,
                          title="A1: rozdeleni priznaku v jednotlivych tridach (trenink)")
    print(f"  graf ulozen: {hist_png}")
    print("  -> Gaussovsky naivni Bayes predpoklada, ze histogram kazdeho priznaku "
          "v ramci jedne tridy odpovida normalnimu rozdeleni.")
    return data


def phase_a2_training(cfg: ExperimentConfig, data: SplitData | None) -> GaussianNB | None:
    """Faze A2 -- trenink: P(c), mu a var kazde tridy, kontrola proti sklearn.

    Parametry
    ---------
    cfg : ExperimentConfig
        Konfigurace experimentu.
    data : SplitData | None
        Data z faze A1.

    Navratova hodnota
    -----------------
    GaussianNB | None
        Natrenovany model, nebo ``None``.
    """
    banner("Faze A2: Trenink naivniho Bayese -- odhad P(c), mu a var")
    if data is None:
        report_skipped("Data kosatcu nejsou k dispozici (faze A1).")
        return None
    tol = cfg.diagnostics.sklearn_tolerance
    try:
        model = build_nbc(cfg.nbc).fit(data.x_train, data.y_train)
        print(f"  model: {model!r}, strategie {model.likelihoods_[0]!r}")
        f0, f1 = data.feature_names
        print(f"  {'trida':12s}{'P(c)':>7s}{'mu ' + f0[:12]:>18s}{'sd':>7s}"
              f"{'mu ' + f1[:12]:>18s}{'sd':>7s}")
        sd = np.sqrt(model.var_)
        for i, name in enumerate(data.class_names):
            print(f"  {name:12s}{model.class_prior_[i]:7.3f}{model.theta_[i, 0]:18.3f}"
                  f"{sd[i, 0]:7.3f}{model.theta_[i, 1]:18.3f}{sd[i, 1]:7.3f}")
        agreement = compare_with_sklearn(model, data)
        report_check(agreement.params < tol,
                     f"Parametry se shoduji se sklearn.naive_bayes.GaussianNB "
                     f"(max. rozdil {agreement.params:.1e}).",
                     f"Parametry se lisi od sklearn (prior {agreement.prior:.1e}, "
                     f"mu {agreement.theta:.1e}, var {agreement.var:.1e}; "
                     f"diagnostics.sklearn_tolerance = {tol:.0e}).")
        gauss_png = os.path.join(cfg.paths.graphs_dir, "a2_histogramy_gauss.png")
        plot_class_histograms(data.x_train, data.y_train, data.feature_names, data.class_names,
                              gauss_png, title="A2: naucene Gaussovy krivky N(mu, var)",
                              theta=model.theta_, var=model.var_)
        print(f"  graf ulozen: {gauss_png}")
        return model
    except NotImplementedError as exc:
        report_not_done(exc)
    except Exception as exc:
        report_implementation_error(exc)
    return None


def phase_a3_inference(cfg: ExperimentConfig, data: SplitData | None,
                       model: GaussianNB | None) -> None:
    """Faze A3 -- vybaveni: predikce, P(c | x), metriky, 2D mapa a 3D graf.

    Parametry
    ---------
    cfg : ExperimentConfig
        Konfigurace experimentu.
    data : SplitData | None
        Data z faze A1.
    model : GaussianNB | None
        Model z faze A2.
    """
    banner("Faze A3: Vybaveni -- P(c | x), hranice trid a sdruzena hustota")
    if data is None or model is None:
        report_skipped("Model kosatcu neni natrenovany (faze A2).")
        return
    graphs = cfg.paths.graphs_dir
    tol = cfg.diagnostics.sklearn_tolerance
    try:
        y_pred = model.predict(data.x_test)
        proba = model.predict_proba(data.x_test)
        i = int(np.argmin(proba.max(axis=1)))       # vzorek s nejnizsi max. P(c | x)
        summary = ", ".join(f"P({n} | x) = {p:.3f}"
                            for n, p in zip(data.class_names, proba[i]))
        print(f"  testovaci vzorek s nejnizsi max. P(c | x), x = {data.x_test[i]}: {summary}")
        print(f"    skutecna trida {data.class_names[data.y_test[i]]}, "
              f"predikce {data.class_names[y_pred[i]]}")
        agreement = compare_with_sklearn(model, data)
        report_check(agreement.joint_log < tol and agreement.prediction_match == 1.0,
                     f"Predikce shodne se sklearn u vsech vzorku, max. rozdil "
                     f"log P(c) + log p(x|c) {agreement.joint_log:.1e}.",
                     f"Neshoda se sklearn: shodnych predikci {agreement.prediction_match:.1%}, "
                     f"max. rozdil log P(c) + log p(x|c) {agreement.joint_log:.1e}.")

        map_png = os.path.join(graphs, "a3_aposteriorni_mapa.png")
        plot_posterior_map(model.predict_proba, data.x_train, data.y_train, data.feature_names,
                           data.class_names, map_png,
                           title="A3: P(c | x), hranice trid a naucene Gaussy (trenink)",
                           theta=model.theta_, var=model.var_)
        landscape_png = os.path.join(graphs, "a3_krajina_3d.png")
        plot_density_landscape_3d(model.predict_joint_log_proba, data.x_train, data.y_train,
                                  data.feature_names, data.class_names, landscape_png,
                                  title="A3: max_c P(c) p(x | c) -- barva = zvolena trida")
        print(f"  grafy ulozeny: {map_png}, {landscape_png}")
        print("  -> Osy elips jsou rovnobezne s osami grafu: naivni Bayes nemodeluje "
              "korelaci priznaku uvnitr tridy (versicolor, virginica).")
    except NotImplementedError as exc:
        report_not_done(exc)
        return
    except Exception as exc:
        report_implementation_error(exc)
        return

    try:
        acc = accuracy(data.y_test, y_pred)
        cm = confusion_matrix(data.y_test, y_pred, labels=np.arange(len(data.class_names)))
        print(f"  accuracy (test): {acc:.3f}")
        print("  matice zamen (radky = skutecnost, sloupce = predikce):")
        for name, row in zip(data.class_names, cm):
            print(f"    {name:12s}" + "".join(f"{v:5d}" for v in row))
        cm_png = os.path.join(graphs, "a3_matice_zamen.png")
        plot_confusion_matrix(cm, data.class_names, cm_png, title="A3: kosatce, test")
        print(f"  graf ulozen: {cm_png}")
    except NotImplementedError as exc:
        report_not_done(exc)
    except Exception as exc:
        report_implementation_error(exc)


def phase_a4_save_load(cfg: ExperimentConfig, data: SplitData | None,
                       model: GaussianNB | None) -> None:
    """Faze A4 -- ulozeni modelu kosatcu do .npz a nacteni do nove instance.

    Parametry
    ---------
    cfg : ExperimentConfig
        Konfigurace experimentu.
    data : SplitData | None
        Data z faze A1.
    model : GaussianNB | None
        Model z faze A2.
    """
    banner("Faze A4: Ulozeni modelu a kontrolni nacteni")
    if data is None or model is None:
        report_skipped("Model kosatcu neni natrenovany (faze A2).")
        return
    tol = cfg.diagnostics.load_tolerance
    path = os.path.join(cfg.paths.models_dir, "nbc_iris.npz")
    os.makedirs(cfg.paths.models_dir, exist_ok=True)
    try:
        model.save(path)
        with np.load(path, allow_pickle=False) as npz:
            arrays = ", ".join(f"{k} {npz[k].shape}" for k in npz.files)
        print(f"  model ulozen: {path} ({os.path.getsize(path)} B)")
        print(f"  obsah: {arrays}")
        loaded = GaussianNB.load(path)
        diff = float(np.abs(loaded.predict_proba(data.x_test)
                            - model.predict_proba(data.x_test)).max())
        report_check(diff < tol,
                     f"Nacteny model dava stejne P(c | x) (max. rozdil {diff:.1e}).",
                     f"Nacteny model se lisi (max. rozdil {diff:.1e}, "
                     f"diagnostics.load_tolerance = {tol:.0e}).")
    except NotImplementedError as exc:
        report_not_done(exc)
    except Exception as exc:
        report_implementation_error(exc)


# ============================================================================ #
#  Cast B: breast cancer                                                       #
# ============================================================================ #
def phase_b1_breast_cancer(cfg: ExperimentConfig) -> tuple[SplitData | None,
                                                          GaussianNB | None]:
    """Faze B1 -- naivni Bayes na 30 priznacich: metriky, sklearn, podteceni.

    Parametry
    ---------
    cfg : ExperimentConfig
        Konfigurace experimentu.

    Navratova hodnota
    -----------------
    tuple[SplitData | None, GaussianNB | None]
        Data (nebo ``None``) a natrenovany model (nebo ``None``).
    """
    banner("Faze B1: Breast cancer -- naivni Bayes na 30 priznacich")
    try:
        x, y, features, classes = load_breast_cancer()
        data = split_dataset(x, y, features, classes, "breast_cancer",
                             cfg.data.test_size, cfg.seed)
    except Exception as exc:
        report_data_error(exc)
        print("  -> Cela cast B se preskoci.")
        return None, None
    print(f"  data: trenink {data.x_train.shape}, test {data.x_test.shape}; "
          f"maligni v testu {int(np.sum(data.y_test == 0))} z {len(data.y_test)}")
    tol = cfg.diagnostics.sklearn_tolerance
    try:
        model = build_nbc(cfg.nbc).fit(data.x_train, data.y_train)
        y_pred = model.predict(data.x_test)
        agreement = compare_with_sklearn(model, data)
        report_check(agreement.joint_log < tol and agreement.prediction_match == 1.0,
                     f"Shoda se sklearn: predikce 100 %, max. rozdil log P(c) + log p(x|c) "
                     f"{agreement.joint_log:.1e}.",
                     f"Neshoda se sklearn: shodnych predikci {agreement.prediction_match:.1%}, "
                     f"max. rozdil {agreement.joint_log:.1e}.")
        n_zero, minimum = count_underflow(model.predict_joint_log_proba(data.x_test))
        print(f"  vypocet v logaritmech: nejmensi log P(c) + log p(x|c) = {minimum:.0f}; "
              f"exp({minimum:.0f}) je ve float64 0.0.")
        print(f"    primym nasobenim 30 hustot by podteklo {n_zero} z "
              f"{data.x_test.shape[0] * len(classes)} hodnot P(c) p(x|c); soucet "
              "logaritmu k podteceni nevede.")
    except NotImplementedError as exc:
        report_not_done(exc)
        return data, None
    except Exception as exc:
        report_implementation_error(exc)
        return data, None

    try:
        acc = accuracy(data.y_test, y_pred)
        cm = confusion_matrix(data.y_test, y_pred, labels=np.array([0, 1]))
        print(f"  accuracy (test): {acc:.3f}")
        print("  matice zamen (radky = skutecnost, sloupce = predikce):")
        for name, row in zip(classes, cm):
            print(f"    {name:10s}" + "".join(f"{v:6d}" for v in row))
        print(f"  maligni nadory predikovane jako benigni (FN): {cm[0, 1]}")
        cm_png = os.path.join(cfg.paths.graphs_dir, "b1_matice_zamen.png")
        plot_confusion_matrix(cm, classes, cm_png, title="B1: naivni Bayes, breast cancer, test")
        print(f"  graf ulozen: {cm_png}")
    except NotImplementedError as exc:
        report_not_done(exc)
    except Exception as exc:
        report_implementation_error(exc)
    return data, model


def phase_b2_baseline(cfg: ExperimentConfig, data: SplitData | None,
                      model: GaussianNB | None) -> None:
    """Faze B2 -- baseline vetsinove tridy a kontrola, zda ji model prekonal o zadany rozdil.

    Parametry
    ---------
    cfg : ExperimentConfig
        Konfigurace experimentu.
    data : SplitData | None
        Data z faze B1.
    model : GaussianNB | None
        Naivni Bayes z faze B1 (``None`` = neni natrenovany).
    """
    banner("Faze B2: Baseline vetsinove tridy -- referencni uroven accuracy")
    if data is None:
        report_skipped("Data breast cancer nejsou k dispozici (faze B1).")
        return
    margin = cfg.diagnostics.baseline_margin
    try:
        baseline = MajorityClassBaseline().fit(data.x_train, data.y_train)
        acc_base = baseline.score(data.x_test, data.y_test)
        print(f"  baseline vzdy predikuje: {data.class_names[baseline.majority_]}")
        print(f"  accuracy baseline (test): {acc_base:.3f}  (model bez vyuziti priznaku)")
    except NotImplementedError as exc:
        report_not_done(exc)
        return
    except Exception as exc:
        report_implementation_error(exc)
        return
    if model is None:
        report_skipped("Naivni Bayes neni natrenovany (faze B1), srovnani nelze provest.")
        return
    acc_nbc = model.score(data.x_test, data.y_test)
    print(f"  accuracy naivniho Bayese (test): {acc_nbc:.3f} "
          f"(rozdil oproti baseline {acc_nbc - acc_base:+.3f})")
    report_check(acc_nbc - acc_base >= margin,
                 f"Model prekonal baseline o vice nez diagnostics.baseline_margin = "
                 f"{margin:.2f}.",
                 f"Model neprekonal baseline o diagnostics.baseline_margin = {margin:.2f}; "
                 "oproti modelu bez priznaku neprinasi podstatne zlepseni.")


def phase_b3_comparison(cfg: ExperimentConfig, data: SplitData | None) -> None:
    """Faze B3 -- srovnani baseline, naivniho Bayese, SVM a MLP jedinou smyckou.

    Parametry
    ---------
    cfg : ExperimentConfig
        Konfigurace experimentu.
    data : SplitData | None
        Data z faze B1.
    """
    banner("Faze B3: Generativni vs. diskriminativni -- srovnani modelu")
    if data is None:
        report_skipped("Data breast cancer nejsou k dispozici (faze B1).")
        return
    try:
        models = build_comparison_models(cfg.nbc, cfg.compare, cfg.seed)
        rows = compare_models(models, data)
        print(f"  {'model':28s}{'trenink':>9s}{'test':>8s}")
        for r in rows:
            if r.acc_test is None:
                print(f"  {r.name:28s}{'-':>9s}{'-':>8s}   [{r.note[:60]}...]")
            else:
                print(f"  {r.name:28s}{r.acc_train:9.3f}{r.acc_test:8.3f}")
        done = [r for r in rows if r.acc_test is not None]
        if not done:
            report_skipped("Zadny model nebylo mozne vyhodnotit, graf se nevykresli.")
            return
        base = next((r.acc_test for r in done if r.name.startswith("baseline")), None)
        comparison_png = os.path.join(cfg.paths.graphs_dir, "b3_srovnani_modelu.png")
        plot_model_comparison([r.name for r in done], [r.acc_test for r in done],
                              comparison_png, title="B3: breast cancer, accuracy na testu",
                              baseline=base)
        print(f"  graf ulozen: {comparison_png}")
        print("  -> SVM a MLP (diskriminativni modely) odhaduji primo hranici trid "
              "a nepredpokladaji nezavislost priznaku; vyzaduji vsak skalovani priznaku "
              "a iteracni trenink.")
    except Exception as exc:
        report_implementation_error(exc)


def main() -> None:
    """Spusti celou pipeline cviceni 13 s ochrannymi bloky u kazde faze."""
    banner("CVICENI 13 -- Naivni Bayesuv klasifikator (NumPy) -- start")

    # --- Config guard -----------------------------------------------------------
    try:
        cfg = load_config()
    except (ValueError, FileNotFoundError) as exc:
        print(f"[CHYBA KONFIGURACE] {exc}")
        sys.exit(1)

    # Cast A: kosatce ve 2D
    data_a = phase_a1_data(cfg)
    model_a = phase_a2_training(cfg, data_a)
    phase_a3_inference(cfg, data_a, model_a)
    phase_a4_save_load(cfg, data_a, model_a)

    # Cast B: breast cancer
    data_b, model_b = phase_b1_breast_cancer(cfg)
    phase_b2_baseline(cfg, data_b, model_b)
    phase_b3_comparison(cfg, data_b)

    banner("CVICENI 13 -- konec")


if __name__ == "__main__":
    main()
