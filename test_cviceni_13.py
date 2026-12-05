# -*- coding: utf-8 -*-

"""
Created on 02. 12. 2026 at 10:20:00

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
    Testy pro cviceni 13 -- naivni Bayesuv klasifikator v NumPy.

    Spousteni:  pytest -v

    Ve stavu kostry se sada nacte a testy, ktere volaji nedokoncene ukoly,
    se oznaci jako xfail (ocekavane selhani s NotImplementedError); sada
    nikdy neskonci nezpracovanym tracebackem. Testy predvyplnenych casti
    (BaseClassifier, LikelihoodStrategy, dataio, utils) projdou v kazdem stavu.

    Referencnim orakulem je sklearn (naive_bayes.GaussianNB, metrics) a rucni
    vzorce v NumPy, nikdy studentsky kod. Testy GaussianNB pouzivaji vlastni
    referencni strategii _RefGaussian (injektovanou tovarnou), takze nezavisi
    na tom, zda student dokoncil GaussianLikelihood; jen integracni test
    pouziva make_likelihood. Modely a grafy se ukladaji jen do pytest tmp_path.

    Devet trid testu:
      TestBaseClassifier        -- abstraktni rozhrani a spolecne score
      TestGaussianLikelihood    -- odhad mu, var a log-hustota (naivni soucet)
      TestMakeLikelihood        -- tovarni funkce a registr jmen
      TestGaussianNB            -- trenink, vybaveni, P(c | x), shoda se sklearn
      TestSaveLoad              -- model do .npz a zpet (bez pickle)
      TestMajorityClassBaseline -- baseline vetsinove tridy
      TestMetrics               -- accuracy a matice zamen proti sklearn
      TestDataAndConfig         -- loadery, rozdeleni, config.yaml
      TestPipelineUtils         -- utils/ a grafy (bez studentskych ukolu)
================================================================================
"""

from __future__ import annotations

import copy
import dataclasses
import os
from functools import partial

import numpy as np
import pytest
from scipy.stats import norm
from sklearn import metrics as skm
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB as SkGaussianNB

from dataio import (
    load_breast_cancer,
    load_config,
    load_iris_2d,
    plot_class_histograms,
    plot_confusion_matrix,
    plot_density_landscape_3d,
    plot_model_comparison,
    plot_posterior_map,
    split_stratified,
    validate_config,
)
from src import (
    BaseClassifier,
    GaussianLikelihood,
    GaussianNB,
    LikelihoodStrategy,
    MajorityClassBaseline,
    accuracy,
    confusion_matrix,
    make_likelihood,
)
from utils import (
    SklearnClassifier,
    SplitData,
    banner,
    build_comparison_models,
    build_nbc,
    compare_models,
    compare_with_sklearn,
    count_underflow,
    report_check,
    report_not_done,
    report_skipped,
    split_dataset,
)

STUB = pytest.mark.xfail(raises=NotImplementedError, strict=False,
                         reason="studentsky ukol jeste neni dokoncen")

ROOT = os.path.dirname(os.path.abspath(__file__))
CONFIG_YAML = os.path.join(ROOT, "config.yaml")
IRIS_FEATURES = ["petal length (cm)", "petal width (cm)"]


# --------------------------------------------------------------------------- #
#  Pomocne funkce a referencni strategie                                      #
# --------------------------------------------------------------------------- #
class _RefGaussian(LikelihoodStrategy):
    """Referencni (testovaci) diagonalni Gauss -- nezavisly na studentskem kodu."""

    name = "gaussian"
    state_keys = ("mu_", "var_")

    def __init__(self) -> None:
        self.mu_ = None
        self.var_ = None

    def fit(self, xc: np.ndarray, var_floor: float) -> "_RefGaussian":
        self.mu_ = xc.mean(axis=0)
        self.var_ = xc.var(axis=0) + var_floor
        return self

    def log_prob(self, x: np.ndarray) -> np.ndarray:
        return norm.logpdf(x, loc=self.mu_, scale=np.sqrt(self.var_)).sum(axis=1)


def _ref_nb(var_smoothing: float = 1e-9) -> GaussianNB:
    """GaussianNB s referencni strategii (testuje jen GaussianNB, ne GaussianLikelihood)."""
    return GaussianNB(_RefGaussian, var_smoothing)


def _iris() -> SplitData:
    """Kosatce 2D rozdelene 70/30 se seedem 42."""
    x, y, f, c = load_iris_2d(IRIS_FEATURES)
    return split_dataset(x, y, f, c, "iris", 0.3, 42)


def _bc() -> SplitData:
    """Breast cancer rozdeleny 70/30 se seedem 42."""
    x, y, f, c = load_breast_cancer()
    return split_dataset(x, y, f, c, "bc", 0.3, 42)


def _toy(seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Tri gaussovske shluky ve 3D, nevyvazene (30 / 20 / 10 bodu)."""
    rng = np.random.default_rng(seed)
    x = np.vstack([rng.normal(0, 1, (30, 3)), rng.normal(3, 0.5, (20, 3)),
                   rng.normal([-3, 2, 0], 2.0, (10, 3))])
    y = np.repeat([0, 1, 2], [30, 20, 10])
    return x, y


# --------------------------------------------------------------------------- #
#  BaseClassifier                                                             #
# --------------------------------------------------------------------------- #
class TestBaseClassifier:
    def test_is_abstract(self):
        with pytest.raises(TypeError):
            BaseClassifier()

    def test_score_is_match_ratio(self):
        class Constant(BaseClassifier):
            def fit(self, x, y):
                return self

            def predict(self, x):
                return np.zeros(len(x), dtype=int)

        model = Constant().fit(None, None)
        score = model.score(np.zeros((4, 1)), np.array([0, 0, 1, 0]))
        assert score == pytest.approx(0.75)
        assert isinstance(score, float)

    def test_all_models_share_interface(self):
        for cls in (GaussianNB, MajorityClassBaseline, SklearnClassifier):
            assert issubclass(cls, BaseClassifier)


# --------------------------------------------------------------------------- #
#  GaussianLikelihood                                                         #
# --------------------------------------------------------------------------- #
class TestGaussianLikelihood:
    def test_interface(self):
        assert issubclass(GaussianLikelihood, LikelihoodStrategy)
        assert GaussianLikelihood.name == "gaussian"
        assert GaussianLikelihood.state_keys == ("mu_", "var_")

    @STUB
    def test_fit_mu_and_var(self):
        x, _ = _toy()
        lik = GaussianLikelihood()
        assert lik.fit(x, 0.0) is lik
        np.testing.assert_allclose(lik.mu_, x.mean(axis=0))
        np.testing.assert_allclose(lik.var_, x.var(axis=0))       # vychyleny odhad (/n)
        assert lik.mu_.shape == (3,) and lik.var_.shape == (3,)

    @STUB
    def test_fit_adds_var_floor(self):
        x = np.array([[1.0, 2.0], [1.0, 4.0], [1.0, 6.0]])       # prvni priznak konstantni
        lik = GaussianLikelihood().fit(x, 0.5)
        np.testing.assert_allclose(lik.var_, [0.5, 8.0 / 3.0 + 0.5])

    @STUB
    def test_log_prob_is_sum_of_logpdf(self):
        x, _ = _toy()
        lik = GaussianLikelihood().fit(x[:30], 1e-3)
        z = x[30:]
        expected = norm.logpdf(z, loc=lik.mu_, scale=np.sqrt(lik.var_)).sum(axis=1)
        out = lik.log_prob(z)
        assert out.shape == (len(z),)
        np.testing.assert_allclose(out, expected, rtol=1e-12, atol=1e-12)

    @STUB
    def test_log_prob_by_hand(self):
        lik = GaussianLikelihood()
        lik.mu_, lik.var_ = np.array([0.0, 1.0]), np.array([1.0, 4.0])
        # log N(0|0,1) + log N(3|1,4) = -1/2 log(2 pi) - 1/2 (log(8 pi) + 1)
        expected = -0.5 * np.log(2 * np.pi) - 0.5 * (np.log(8 * np.pi) + 1.0)
        assert lik.log_prob(np.array([[0.0, 3.0]]))[0] == pytest.approx(expected)

    @STUB
    def test_log_prob_no_underflow(self):
        lik = GaussianLikelihood().fit(np.random.default_rng(1).normal(size=(50, 30)), 1e-9)
        out = lik.log_prob(np.full((1, 30), 40.0))      # daleko od dat
        assert np.isfinite(out).all() and out[0] < -1000

    def test_state_dict_round_trip(self):
        lik = GaussianLikelihood()
        lik.mu_, lik.var_ = np.array([1.0, 2.0]), np.array([0.5, 0.25])
        restored = GaussianLikelihood().load_state_dict(lik.state_dict())
        np.testing.assert_array_equal(restored.mu_, lik.mu_)
        np.testing.assert_array_equal(restored.var_, lik.var_)
        with pytest.raises(ValueError):
            GaussianLikelihood().load_state_dict({"mu_": np.zeros(2)})


# --------------------------------------------------------------------------- #
#  make_likelihood                                                            #
# --------------------------------------------------------------------------- #
class TestMakeLikelihood:
    @STUB
    def test_gaussian(self):
        assert isinstance(make_likelihood("gaussian"), GaussianLikelihood)

    @STUB
    def test_new_instance_per_call(self):
        assert make_likelihood("gaussian") is not make_likelihood("gaussian")

    @STUB
    def test_unknown_name(self):
        with pytest.raises(ValueError, match="gaussian"):
            make_likelihood("bernoulli")


# --------------------------------------------------------------------------- #
#  GaussianNB                                                                 #
# --------------------------------------------------------------------------- #
class TestGaussianNB:
    def test_constructor(self):
        model = GaussianNB(_RefGaussian, 1e-6)
        assert model.var_smoothing == 1e-6
        with pytest.raises(TypeError):
            GaussianNB("gaussian")
        with pytest.raises(ValueError):
            GaussianNB(_RefGaussian, -1.0)

    def test_var_floor(self):
        x, _ = _toy()
        assert GaussianNB(_RefGaussian, 0.01)._var_floor(x) == pytest.approx(
            0.01 * x.var(axis=0).max())

    @STUB
    def test_fit_class_priors(self):
        x, y = _toy()
        model = _ref_nb()
        assert model.fit(x, y) is model
        np.testing.assert_array_equal(model.classes_, [0, 1, 2])
        np.testing.assert_allclose(model.class_prior_, [0.5, 1 / 3, 1 / 6])
        assert isinstance(model.class_prior_, np.ndarray)

    @STUB
    def test_fit_one_strategy_per_class(self):
        x, y = _toy()
        calls = []

        def factory():
            calls.append(1)
            return _RefGaussian()

        model = GaussianNB(factory).fit(x, y)
        assert len(calls) == 3 and len(model.likelihoods_) == 3
        assert len({id(lik) for lik in model.likelihoods_}) == 3
        np.testing.assert_allclose(model.likelihoods_[1].mu_, x[y == 1].mean(axis=0))

    @STUB
    @pytest.mark.parametrize("load", [_iris, _bc], ids=["iris", "breast_cancer"])
    def test_params_match_sklearn(self, load):
        data = load()
        model = _ref_nb().fit(data.x_train, data.y_train)
        ref = SkGaussianNB().fit(data.x_train, data.y_train)
        np.testing.assert_allclose(model.class_prior_, ref.class_prior_, rtol=1e-12)
        np.testing.assert_allclose(model.theta_, ref.theta_, rtol=1e-12)
        np.testing.assert_allclose(model.var_, ref.var_, rtol=1e-12)

    @STUB
    @pytest.mark.parametrize("load", [_iris, _bc], ids=["iris", "breast_cancer"])
    def test_joint_log_and_predict_match_sklearn(self, load):
        data = load()
        model = _ref_nb().fit(data.x_train, data.y_train)
        ref = SkGaussianNB().fit(data.x_train, data.y_train)
        jll = model.predict_joint_log_proba(data.x_test)
        assert jll.shape == (len(data.x_test), len(ref.classes_))
        np.testing.assert_allclose(jll, ref.predict_joint_log_proba(data.x_test), atol=1e-8)
        np.testing.assert_array_equal(model.predict(data.x_test), ref.predict(data.x_test))

    @STUB
    def test_predict_proba_matches_sklearn(self):
        data = _bc()
        model = _ref_nb().fit(data.x_train, data.y_train)
        ref = SkGaussianNB().fit(data.x_train, data.y_train)
        proba = model.predict_proba(data.x_test)
        np.testing.assert_allclose(proba.sum(axis=1), 1.0)
        np.testing.assert_allclose(proba, ref.predict_proba(data.x_test), atol=1e-10)

    @STUB
    def test_predict_proba_stable_far_from_data(self):
        x, y = _toy()
        model = _ref_nb().fit(x, y)
        proba = model.predict_proba(np.array([[60.0, -60.0, 60.0]]))   # jll ~ -10^4
        assert np.isfinite(proba).all()
        assert proba.sum() == pytest.approx(1.0)

    @STUB
    def test_arbitrary_class_labels(self):
        x, y = _toy()
        labels = np.array(["benigni", "maligni", "nejasne"])[y]
        model = _ref_nb().fit(x, labels)
        np.testing.assert_array_equal(model.classes_, ["benigni", "maligni", "nejasne"])
        assert set(model.predict(x)) <= set(model.classes_)
        assert model.score(x, labels) > 0.9

    @STUB
    def test_integration_with_make_likelihood(self):
        data = _iris()
        model = GaussianNB(partial(make_likelihood, "gaussian")).fit(data.x_train, data.y_train)
        ref = SkGaussianNB().fit(data.x_train, data.y_train)
        np.testing.assert_array_equal(model.predict(data.x_test), ref.predict(data.x_test))
        assert model.score(data.x_test, data.y_test) == pytest.approx(
            ref.score(data.x_test, data.y_test))


# --------------------------------------------------------------------------- #
#  save / load                                                                #
# --------------------------------------------------------------------------- #
class TestSaveLoad:
    @STUB
    def test_keys_and_no_pickle(self, tmp_path):
        data = _iris()
        model = _ref_nb().fit(data.x_train, data.y_train)
        path = str(tmp_path / "nbc.npz")
        model.save(path)
        with np.load(path, allow_pickle=False) as npz:
            assert set(npz.files) == {"classes", "prior", "smoothing", "likelihood",
                                      "lik_mu_", "lik_var_"}
            assert npz["lik_mu_"].shape == (3, 2)
            assert str(npz["likelihood"]) == "gaussian"
            assert all(npz[k].dtype != object for k in npz.files)

    @STUB
    def test_round_trip(self, tmp_path):
        data = _bc()
        model = _ref_nb(1e-6).fit(data.x_train, data.y_train)
        path = str(tmp_path / "nbc.npz")
        model.save(path)
        loaded = GaussianNB.load(path)        # strategie pres make_likelihood
        assert loaded.var_smoothing == pytest.approx(1e-6)
        np.testing.assert_array_equal(loaded.classes_, model.classes_)
        np.testing.assert_allclose(loaded.predict_proba(data.x_test),
                                   model.predict_proba(data.x_test), atol=1e-12)
        assert all(isinstance(lik, GaussianLikelihood) for lik in loaded.likelihoods_)

    @STUB
    def test_round_trip_string_labels(self, tmp_path):
        x, y = _toy()
        labels = np.array(["a", "b", "c"])[y]
        model = _ref_nb().fit(x, labels)
        path = str(tmp_path / "nbc.npz")
        model.save(path)
        np.testing.assert_array_equal(GaussianNB.load(path).predict(x), model.predict(x))

    @STUB
    def test_wrong_extension(self, tmp_path):
        x, y = _toy()
        with pytest.raises(AssertionError):
            _ref_nb().fit(x, y).save(str(tmp_path / "nbc.pkl"))


# --------------------------------------------------------------------------- #
#  MajorityClassBaseline                                                      #
# --------------------------------------------------------------------------- #
class TestMajorityClassBaseline:
    @STUB
    def test_majority_class(self):
        y = np.array([2, 0, 2, 1, 2])
        model = MajorityClassBaseline()
        assert model.fit(np.zeros((5, 1)), y) is model
        assert model.majority_ == 2
        np.testing.assert_array_equal(model.predict(np.zeros((3, 4))), [2, 2, 2])

    @STUB
    def test_tie_smallest_class_wins(self):
        model = MajorityClassBaseline().fit(np.zeros((4, 1)), np.array([1, 0, 1, 0]))
        assert model.majority_ == 0

    @STUB
    def test_breast_cancer(self):
        data = _bc()
        model = MajorityClassBaseline().fit(data.x_train, data.y_train)
        expected = np.mean(data.y_test == np.bincount(data.y_train).argmax())
        assert model.score(data.x_test, data.y_test) == pytest.approx(expected)
        assert model.predict(data.x_test).shape == data.y_test.shape


# --------------------------------------------------------------------------- #
#  Metriky                                                                    #
# --------------------------------------------------------------------------- #
class TestMetrics:
    @STUB
    def test_accuracy_matches_sklearn(self):
        rng = np.random.default_rng(3)
        a, b = rng.integers(0, 3, 50), rng.integers(0, 3, 50)
        out = accuracy(a, b)
        assert isinstance(out, float)
        assert out == pytest.approx(skm.accuracy_score(a, b))

    @STUB
    def test_confusion_matrix_matches_sklearn(self):
        rng = np.random.default_rng(4)
        a, b = rng.integers(0, 3, 80), rng.integers(0, 3, 80)
        cm = confusion_matrix(a, b)
        np.testing.assert_array_equal(cm, skm.confusion_matrix(a, b))
        assert cm.dtype.kind == "i" and cm.sum() == 80

    @STUB
    def test_confusion_matrix_labels_and_order(self):
        a = np.array([-1, 1, 1, -1, 1])
        b = np.array([-1, -1, 1, 1, 1])
        np.testing.assert_array_equal(confusion_matrix(a, b), [[1, 1], [1, 2]])
        np.testing.assert_array_equal(confusion_matrix(a, b, labels=np.array([1, -1])),
                                      [[2, 1], [1, 1]])

    @STUB
    def test_confusion_matrix_missing_class(self):
        cm = confusion_matrix(np.array([0, 0]), np.array([0, 0]), labels=np.array([0, 1, 2]))
        np.testing.assert_array_equal(cm, [[2, 0, 0], [0, 0, 0], [0, 0, 0]])

    @STUB
    def test_confusion_matrix_string_labels(self):
        a = np.array(["m", "b", "b"])
        b = np.array(["b", "b", "m"])
        np.testing.assert_array_equal(confusion_matrix(a, b),
                                      skm.confusion_matrix(a, b, labels=["b", "m"]))


# --------------------------------------------------------------------------- #
#  Data a konfigurace                                                         #
# --------------------------------------------------------------------------- #
class TestDataAndConfig:
    def test_iris_2d(self):
        x, y, f, c = load_iris_2d(IRIS_FEATURES)
        assert x.shape == (150, 2) and set(y) == {0, 1, 2}
        assert f == IRIS_FEATURES and c == ["setosa", "versicolor", "virginica"]
        with pytest.raises(ValueError, match="povolene"):
            load_iris_2d(["petal length (cm)", "barva"])

    def test_breast_cancer(self):
        x, y, f, c = load_breast_cancer()
        assert x.shape == (569, 30) and len(f) == 30
        assert c == ["maligni", "benigni"] and int(np.sum(y == 0)) == 212

    def test_stratification(self):
        x, y, *_ = load_breast_cancer()
        x_tr, x_te, y_tr, y_te = split_stratified(x, y, 0.3, 42)
        assert len(x_te) == 171 and len(x_tr) == 398
        assert np.mean(y_tr) == pytest.approx(np.mean(y), abs=0.01)
        assert np.mean(y_te) == pytest.approx(np.mean(y), abs=0.01)
        with pytest.raises(ValueError):
            split_stratified(x, y, 1.5, 0)

    def test_load_config(self):
        cfg = load_config(CONFIG_YAML)
        assert cfg.nbc.likelihood == "gaussian"
        assert cfg.data.iris_features == IRIS_FEATURES
        assert cfg.paths.models_dir == "models"
        assert cfg.compare.mlp_hidden == [32]

    @pytest.mark.parametrize("section, key, value", [
        ("data", "test_size", 1.0),
        ("data", "iris_features", ["petal length (cm)"]),
        ("nbc", "likelihood", "bernoulli"),
        ("nbc", "var_smoothing", -1e-9),
        ("compare", "svm_c", 0.0),
        ("compare", "mlp_hidden", []),
        ("diagnostics", "baseline_margin", 1.0),
        ("diagnostics", "load_tolerance", 0.0),
    ])
    def test_validation(self, section, key, value):
        cfg = copy.deepcopy(load_config(CONFIG_YAML))
        setattr(getattr(cfg, section), key, value)
        with pytest.raises(ValueError, match=f"{section}.{key}"):
            validate_config(cfg)

    def test_invalid_config_files(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_config(str(tmp_path / "missing.yaml"))
        broken = tmp_path / "broken.yaml"
        broken.write_text("paths: [\n", encoding="utf-8")
        with pytest.raises(ValueError, match="YAML"):
            load_config(str(broken))
        incomplete = tmp_path / "incomplete.yaml"
        incomplete.write_text("paths: {graphs_dir: g, models_dir: m}\n", encoding="utf-8")
        with pytest.raises(ValueError, match="data"):
            load_config(str(incomplete))


# --------------------------------------------------------------------------- #
#  utils/ a grafy -- bez studentskych ukolu                                   #
# --------------------------------------------------------------------------- #
class TestPipelineUtils:
    def test_adapter_scales_from_train_only(self):
        data = _bc()
        model = SklearnClassifier(LogisticRegression(max_iter=1000)).fit(data.x_train,
                                                                         data.y_train)
        np.testing.assert_allclose(model.scaler_.mean_, data.x_train.mean(axis=0))
        assert model.score(data.x_test, data.y_test) > 0.9
        assert model.estimator is not model.model_          # puvodni odhadovac nedotcen

    def test_adapter_without_scaling(self):
        x, y = _toy()
        model = SklearnClassifier(LogisticRegression(max_iter=1000), scale=False).fit(x, y)
        assert model.scaler_ is None and model.predict(x).shape == y.shape
        with pytest.raises(RuntimeError):
            SklearnClassifier(LogisticRegression()).predict(x)

    def test_build_nbc_injects_factory(self):
        cfg = load_config(CONFIG_YAML)
        model = build_nbc(cfg.nbc)
        assert isinstance(model, GaussianNB)
        assert isinstance(model.likelihood_factory, partial)
        assert model.likelihood_factory.args == ("gaussian",)
        assert model.var_smoothing == cfg.nbc.var_smoothing

    def test_compare_with_sklearn_on_reference_model(self):
        data = _iris()
        model = SkGaussianNB().fit(data.x_train, data.y_train)   # stejne rozhrani jako nase
        agreement = compare_with_sklearn(model, data)
        assert agreement.params == 0.0 and agreement.joint_log == 0.0
        assert agreement.prediction_match == 1.0

    def test_compare_models_survives_unfinished_model(self):
        class Unfinished(BaseClassifier):
            def fit(self, x, y):
                raise NotImplementedError("Úkol: test")

            def predict(self, x):
                raise NotImplementedError("Úkol: test")

        data = _bc()
        rows = compare_models({"unfinished": Unfinished(),
                               "logreg": SklearnClassifier(LogisticRegression(max_iter=1000))},
                              data)
        assert rows[0].acc_test is None and "NENI HOTOVO" in rows[0].note
        assert rows[1].acc_test > 0.9

    def test_build_comparison_models(self):
        cfg = load_config(CONFIG_YAML)
        models = build_comparison_models(cfg.nbc, cfg.compare, cfg.seed)
        assert len(models) == 4
        assert all(isinstance(m, BaseClassifier) for m in models.values())
        assert isinstance(next(iter(models.values())), MajorityClassBaseline)

    def test_count_underflow(self):
        n_zero, minimum = count_underflow(np.array([[-10.0, -800.0], [-2000.0, 0.0]]))
        assert n_zero == 2 and minimum == -2000.0

    def test_messages(self, capsys):
        banner("Faze X")
        report_not_done(NotImplementedError("Úkol: neco"))
        report_skipped("duvod")
        report_check(True, "dobre", "spatne")
        report_check(False, "dobre", "spatne")
        out = capsys.readouterr().out
        for tag in ("Faze X", "[NENI HOTOVO] Úkol: neco", "[PRESKOCENO] duvod",
                    "[OK] dobre", "[CHYBA] spatne"):
            assert tag in out

    def test_containers(self):
        fields = {f.name for f in dataclasses.fields(SplitData)}
        assert {"x_train", "x_test", "y_train", "y_test", "class_names"} <= fields

    def test_plots(self, tmp_path):
        data = _iris()
        ref = SkGaussianNB().fit(data.x_train, data.y_train)
        paths = [str(tmp_path / f"{i}.png") for i in range(5)]
        plot_class_histograms(data.x_train, data.y_train, data.feature_names,
                              data.class_names, paths[0], "t", ref.theta_, ref.var_)
        plot_posterior_map(ref.predict_proba, data.x_train, data.y_train, data.feature_names,
                           data.class_names, paths[1], "t", ref.theta_, ref.var_)
        plot_density_landscape_3d(ref.predict_joint_log_proba, data.x_train, data.y_train,
                                  data.feature_names, data.class_names, paths[2], "t")
        plot_confusion_matrix(np.array([[5, 1], [0, 4]]), ["a", "b"], paths[3], "t")
        plot_model_comparison(["a", "b"], [0.6, 0.9], paths[4], "t", baseline=0.6)
        assert all(os.path.getsize(p) > 0 for p in paths)
