"""
test_analysis_ml_pipeline.py

Unit tests for mito_marker.analysis.ml_pipeline.

Covers:
  _build_model():
    - Returns correct sklearn class for each (model_name, task_type) pair.
    - XGBoost returns XGBClassifier / XGBRegressor.
    - Unknown model_name raises ValueError.

  _apply_feature_name_filter():
    - None override → returns full matrix and names unchanged.
    - Subset list → correct column selection.
    - Non-existent name → raises ValueError.

  run_ml_analysis():
    - SingleMito + StandardCV + RandomForest + classification:
        results dict contains all expected keys.
        results stored in .uns["ml_results"].
        n_samples equals n_obs.
    - LOGO evaluation: logo_per_subject_scores has one key per unique subject.
    - Bags strategy: n_samples == n_subjects * bags_per_subject;
        feature_names contain "__mean" suffixes.
    - Regression task: r2_score present, classification_report absent (None).
    - compute_shap=False: shap_values is None.
    - feature_names_override bypasses get_selected_data_matrix().

  SHAP:
    - LOGO + KernelExplainer explains a reproducible random draw of each
      left-out fold (_sample_shap_evaluation_rows), not its first rows.
    - KernelExplainer estimates every feature (no l1 selection to 10 features)
      and is reproducible for a given seed, without changing numpy's global
      random state (_compute_shap_values, ADR-027).
    - The console explains each SHAP figure (method, output, sign, samples).
    - Beeswarm, LOGO bar chart and waterfall draw the top max_display features
      only, with no "Sum of N other features" / "other features" row.
    - ml_config["shap_max_display"] sets that number in run_ml_analysis().
    - run_ml_analysis() returns the feature-group shares (StandardCV and LOGO),
      with one "True class" row per class.

  run_feature_subset_challenge():
    - Returns a DataFrame with one row per subset.
    - "All" subset (None value) runs on all features.
    - include_bags_trend_heterogeneity=True with SingleMito emits UserWarning.
    - Result stored in .uns["ml_subset_challenge_results"].

  get_sfc_feature_subsets():
    - Returns dict with "Morpho" and "Spectral" keys.
    - FSC/SSC channels go to "Morpho".
    - UV/V/B channels go to "Spectral".
"""

import warnings

import anndata
import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import ElasticNet as SklearnElasticNet
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.svm import SVC, SVR

from mito_marker.analysis.ml_config import get_default_ml_config
from mito_marker.analysis.ml_pipeline import (
    _apply_feature_name_filter,
    _build_fold_shap_explainer,
    _build_model,
    _describe_logo_shap_samples,
    _class_display_order,
    _compute_shap_values,
    _draw_logo_shap_beeswarm,
    _draw_shap_beeswarm,
    _draw_shap_waterfall,
    _expected_rank_class_ranks,
    _label_with_direction,
    _normalize_shap_to_importance,
    _plot_logo_shap_bar,
    _print_shap_method_block,
    _run_shap,
    _sample_shap_evaluation_rows,
    _select_bag_features_pipeline,
    _shap_output_is_probability,
    _spearman_by_feature,
    _validate_shap_class_order,
    _weight_by_class_rank,
    get_sfc_feature_subsets,
    run_feature_subset_challenge,
    run_ml_analysis,
)
from mito_marker.analysis.selection import _ANALYSIS_CONFIG_KEY


# ---------------------------------------------------------------------------
# Shared fixture factory
# ---------------------------------------------------------------------------


def _make_test_anndata(
    n_obs: int = 120,
    n_vars: int = 10,
    n_subjects: int = 3,
) -> anndata.AnnData:
    """
    Build a minimal AnnData for ML pipeline tests.

    3 subjects × 40 observations each (default n_obs=120).
    .obs has: subject_ID, age_group (binary), age (continuous).
    .var has: is_non_analytical=False for all features.
    """
    assert n_obs % n_subjects == 0, "n_obs must be divisible by n_subjects"
    mitos_per_subject = n_obs // n_subjects

    rng = np.random.default_rng(0)
    data_matrix = rng.random((n_obs, n_vars)).astype(np.float32)

    subjects = [f"S{i:02d}" for i in range(n_subjects)]
    subject_ids = np.repeat(subjects, mitos_per_subject)
    age_group_labels = np.where(subject_ids == subjects[0], "Young", "Old")
    # Assign distinct ages per subject for regression.
    age_values = np.where(subject_ids == subjects[0], 5.0, 20.0)

    obs_dataframe = pd.DataFrame(
        {
            "subject_ID": subject_ids,
            "age_group":  age_group_labels,
            "age":        age_values,
        },
        index=[f"obs_{i}" for i in range(n_obs)],
    )
    var_dataframe = pd.DataFrame(
        {
            "is_non_analytical": [False] * n_vars,
        },
        index=[f"feature_{i}" for i in range(n_vars)],
    )
    test_anndata = anndata.AnnData(X=data_matrix, obs=obs_dataframe, var=var_dataframe)
    # Initialise analysis_config so get_selected_data_matrix() works without error.
    test_anndata.uns[_ANALYSIS_CONFIG_KEY] = {"active_layer": None, "active_selection": None}
    return test_anndata


def _base_classification_config() -> dict:
    """Return a minimal classification config suitable for fast tests."""
    config = get_default_ml_config()
    config["task_type"] = "classification"
    config["target_obs_column"] = "age_group"
    config["subject_id_column"] = "subject_ID"
    config["strategy"] = "SingleMito"
    config["model_name"] = "RandomForest"
    config["model_params"] = {"n_estimators": 10, "max_depth": 3}
    config["evaluation_strategy"] = "StandardCV"
    config["n_folds"] = 2
    config["compute_shap"] = False
    config["random_state"] = 42
    return config


def _base_regression_config() -> dict:
    config = _base_classification_config()
    config["task_type"] = "regression"
    config["target_obs_column"] = "age"
    config["model_params"] = {"n_estimators": 10, "max_depth": 3}
    return config


# ---------------------------------------------------------------------------
# Tests: _build_model
# ---------------------------------------------------------------------------


class TestBuildModel:
    def test_randomforest_classification(self):
        model = _build_model("RandomForest", "classification", {}, 42)
        assert isinstance(model, RandomForestClassifier)

    def test_randomforest_regression(self):
        model = _build_model("RandomForest", "regression", {}, 42)
        assert isinstance(model, RandomForestRegressor)

    def test_elasticnet_classification(self):
        model = _build_model("ElasticNet", "classification", {}, 42)
        assert isinstance(model, LogisticRegression)

    def test_elasticnet_regression(self):
        model = _build_model("ElasticNet", "regression", {}, 42)
        assert isinstance(model, SklearnElasticNet)

    def test_mlp_classification(self):
        model = _build_model("MLP", "classification", {}, 42)
        assert isinstance(model, MLPClassifier)

    def test_mlp_regression(self):
        model = _build_model("MLP", "regression", {}, 42)
        assert isinstance(model, MLPRegressor)

    def test_svm_classification(self):
        model = _build_model("SVM", "classification", {}, 42)
        assert isinstance(model, SVC)

    def test_svm_regression(self):
        model = _build_model("SVM", "regression", {}, 42)
        assert isinstance(model, SVR)

    def test_xgboost_classification(self):
        xgb = pytest.importorskip("xgboost")
        model = _build_model("XGBoost", "classification", {}, 42)
        assert isinstance(model, xgb.XGBClassifier)

    def test_xgboost_regression(self):
        xgb = pytest.importorskip("xgboost")
        model = _build_model("XGBoost", "regression", {}, 42)
        assert isinstance(model, xgb.XGBRegressor)

    def test_extratrees_classification(self):
        model = _build_model("ExtraTrees", "classification", {}, 42)
        assert isinstance(model, ExtraTreesClassifier)

    def test_extratrees_regression(self):
        model = _build_model("ExtraTrees", "regression", {}, 42)
        assert isinstance(model, ExtraTreesRegressor)

    def test_gradientboosting_classification(self):
        model = _build_model("GradientBoosting", "classification", {}, 42)
        assert isinstance(model, GradientBoostingClassifier)

    def test_gradientboosting_regression(self):
        model = _build_model("GradientBoosting", "regression", {}, 42)
        assert isinstance(model, GradientBoostingRegressor)

    def test_gaussiannb_classification(self):
        model = _build_model("GaussianNB", "classification", {}, 42)
        assert isinstance(model, GaussianNB)

    def test_gaussiannb_regression_raises_value_error(self):
        with pytest.raises(ValueError, match="classification-only"):
            _build_model("GaussianNB", "regression", {}, 42)

    def test_kneighbors_classification(self):
        model = _build_model("KNeighbors", "classification", {}, 42)
        assert isinstance(model, KNeighborsClassifier)

    def test_kneighbors_regression(self):
        model = _build_model("KNeighbors", "regression", {}, 42)
        assert isinstance(model, KNeighborsRegressor)

    def test_unknown_model_raises_value_error(self):
        with pytest.raises(ValueError, match="Unknown model_name"):
            _build_model("LightGBM", "classification", {}, 42)

    def test_model_params_forwarded(self):
        model = _build_model(
            "RandomForest", "classification", {"n_estimators": 7, "max_depth": 2}, 42
        )
        assert model.n_estimators == 7
        assert model.max_depth == 2

    def test_random_state_propagated(self):
        model_42 = _build_model("RandomForest", "classification", {}, 42)
        model_99 = _build_model("RandomForest", "classification", {}, 99)
        assert model_42.random_state == 42
        assert model_99.random_state == 99


# ---------------------------------------------------------------------------
# Tests: _build_fold_shap_explainer — routes each model family to the
# explainer type that "makes the most sense" for it (exact TreeExplainer for
# every tree ensemble, exact LinearExplainer for ElasticNet, model-agnostic
# KernelExplainer as the fallback for everything without a dedicated one).
# ---------------------------------------------------------------------------


class TestBuildFoldShapExplainer:
    def _make_fit_data(self):
        rng = np.random.default_rng(0)
        X_train = rng.random((30, 4))
        y_train = np.array([0, 1] * 15)
        return X_train, y_train

    @pytest.mark.parametrize("model_name", ["RandomForest", "ExtraTrees", "GradientBoosting"])
    def test_tree_models_use_tree_explainer(self, model_name):
        shap = pytest.importorskip("shap")
        X_train, y_train = self._make_fit_data()
        model = _build_model(model_name, "classification", {"n_estimators": 5, "max_depth": 2}, 42)
        model.fit(X_train, y_train)

        explainer, explainer_type = _build_fold_shap_explainer(model, model_name, X_train, "classification")
        assert explainer_type == "TreeExplainer"
        assert isinstance(explainer, shap.TreeExplainer)

    def test_elasticnet_uses_linear_explainer(self):
        shap = pytest.importorskip("shap")
        X_train, y_train = self._make_fit_data()
        model = _build_model("ElasticNet", "classification", {}, 42)
        model.fit(X_train, y_train)

        explainer, explainer_type = _build_fold_shap_explainer(model, "ElasticNet", X_train, "classification")
        assert explainer_type == "LinearExplainer"
        assert isinstance(explainer, shap.LinearExplainer)

    @pytest.mark.parametrize("model_name", ["GaussianNB", "KNeighbors", "MLP", "SVM"])
    def test_no_dedicated_explainer_models_use_kernel_explainer(self, model_name):
        shap = pytest.importorskip("shap")
        X_train, y_train = self._make_fit_data()
        model = _build_model(model_name, "classification", {}, 42)
        model.fit(X_train, y_train)

        explainer, explainer_type = _build_fold_shap_explainer(model, model_name, X_train, "classification")
        assert explainer_type == "KernelExplainer"
        assert isinstance(explainer, shap.KernelExplainer)


# ---------------------------------------------------------------------------
# Tests: _apply_feature_name_filter
# ---------------------------------------------------------------------------


class TestApplyFeatureNameFilter:
    def setup_method(self):
        rng = np.random.default_rng(1)
        self.matrix = rng.random((10, 4))
        self.names = ["CH0", "CH1", "CH2", "CH3"]

    def test_none_override_returns_full_matrix(self):
        filtered_matrix, filtered_names = _apply_feature_name_filter(
            self.matrix, self.names, ["CH0", "CH1", "CH2", "CH3"]
        )
        assert filtered_matrix.shape == (10, 4)
        assert filtered_names == self.names

    def test_subset_returns_correct_columns(self):
        filtered_matrix, filtered_names = _apply_feature_name_filter(
            self.matrix, self.names, ["CH0", "CH2"]
        )
        assert filtered_matrix.shape == (10, 2)
        assert filtered_names == ["CH0", "CH2"]
        # Verify the actual column values match.
        np.testing.assert_array_equal(filtered_matrix[:, 0], self.matrix[:, 0])
        np.testing.assert_array_equal(filtered_matrix[:, 1], self.matrix[:, 2])

    def test_nonexistent_name_raises_value_error(self):
        with pytest.raises(ValueError, match="NONEXISTENT"):
            _apply_feature_name_filter(self.matrix, self.names, ["CH0", "NONEXISTENT"])


# ---------------------------------------------------------------------------
# Tests: run_ml_analysis — StandardCV + SingleMito
# ---------------------------------------------------------------------------


class TestRunMlAnalysisStandardCV:
    def test_results_dict_has_all_classification_keys(self):
        test_anndata = _make_test_anndata()
        config = _base_classification_config()

        results = run_ml_analysis(test_anndata, ml_config=config)

        expected_keys = [
            "ml_config", "n_samples", "n_features", "feature_names",
            "evaluation_strategy", "task_type",
            "classification_report", "confusion_matrix", "roc_auc",
            "cv_scores_accuracy", "mean_accuracy", "std_accuracy",
            "shap_values", "shap_explainer_type", "shap_feature_names",
        ]
        for key in expected_keys:
            assert key in results, f"Missing key in results: '{key}'"

    def test_results_stored_in_uns(self):
        test_anndata = _make_test_anndata()
        config = _base_classification_config()

        run_ml_analysis(test_anndata, ml_config=config)

        assert "ml_results" in test_anndata.uns

    def test_n_samples_equals_n_obs_for_singlemito(self):
        test_anndata = _make_test_anndata(n_obs=120)
        config = _base_classification_config()
        config["strategy"] = "SingleMito"

        results = run_ml_analysis(test_anndata, ml_config=config)

        assert results["n_samples"] == 120

    def test_mean_accuracy_between_zero_and_one(self):
        test_anndata = _make_test_anndata()
        config = _base_classification_config()

        results = run_ml_analysis(test_anndata, ml_config=config)

        assert 0.0 <= results["mean_accuracy"] <= 1.0

    def test_compute_shap_false_returns_none(self):
        test_anndata = _make_test_anndata()
        config = _base_classification_config()
        config["compute_shap"] = False

        results = run_ml_analysis(test_anndata, ml_config=config)

        assert results["shap_values"] is None
        assert results["shap_explainer_type"] is None
        assert results["shap_feature_names"] is None

    def test_feature_names_list_correct_length(self):
        test_anndata = _make_test_anndata(n_vars=10)
        config = _base_classification_config()

        results = run_ml_analysis(test_anndata, ml_config=config)

        assert results["n_features"] == len(results["feature_names"])


# ---------------------------------------------------------------------------
# Tests: run_ml_analysis — LOGO evaluation
# ---------------------------------------------------------------------------


class TestRunMlAnalysisLogo:
    def test_logo_per_subject_scores_keys(self):
        test_anndata = _make_test_anndata(n_obs=120, n_subjects=3)
        config = _base_classification_config()
        config["evaluation_strategy"] = "LOGO"

        results = run_ml_analysis(test_anndata, ml_config=config)

        per_subject_scores = results.get("logo_per_subject_scores")
        assert per_subject_scores is not None
        assert len(per_subject_scores) == 3  # 3 subjects

    def test_logo_cv_scores_length(self):
        test_anndata = _make_test_anndata(n_obs=120, n_subjects=3)
        config = _base_classification_config()
        config["evaluation_strategy"] = "LOGO"

        results = run_ml_analysis(test_anndata, ml_config=config)

        assert len(results["cv_scores_accuracy"]) == 3


# ---------------------------------------------------------------------------
# Tests: run_ml_analysis — Bags strategy
# ---------------------------------------------------------------------------


class TestRunMlAnalysisBags:
    def test_bags_n_samples(self):
        n_subjects = 3
        bags_per_subject = 5
        test_anndata = _make_test_anndata(n_obs=120, n_subjects=n_subjects)
        config = _base_classification_config()
        config["strategy"] = "Bags"
        config["bags_per_subject"] = bags_per_subject
        config["mitos_per_bag"] = 10
        config["bag_statistics"] = ["mean", "std"]

        results = run_ml_analysis(test_anndata, ml_config=config)

        assert results["n_samples"] == n_subjects * bags_per_subject

    def test_bags_feature_names_have_stat_suffixes(self):
        test_anndata = _make_test_anndata()
        config = _base_classification_config()
        config["strategy"] = "Bags"
        config["bags_per_subject"] = 4
        config["mitos_per_bag"] = 10
        config["bag_statistics"] = ["mean", "std"]

        results = run_ml_analysis(test_anndata, ml_config=config)

        assert any("__mean" in name for name in results["feature_names"])
        assert any("__std" in name for name in results["feature_names"])


# ---------------------------------------------------------------------------
# Tests: run_ml_analysis — regression
# ---------------------------------------------------------------------------


class TestRunMlAnalysisRegression:
    def test_regression_keys_present(self):
        test_anndata = _make_test_anndata()
        config = _base_regression_config()

        results = run_ml_analysis(test_anndata, ml_config=config)

        assert "r2_score" in results
        assert results["r2_score"] is not None
        assert "mae" in results
        assert "rmse" in results

    def test_classification_keys_absent_for_regression(self):
        test_anndata = _make_test_anndata()
        config = _base_regression_config()

        results = run_ml_analysis(test_anndata, ml_config=config)

        # Classification-specific keys must be None for regression.
        assert results.get("classification_report") is None
        assert results.get("mean_accuracy") is None


# ---------------------------------------------------------------------------
# Tests: run_ml_analysis — feature_names_override
# ---------------------------------------------------------------------------


class TestFeatureNamesOverride:
    def test_override_restricts_features(self):
        test_anndata = _make_test_anndata(n_vars=10)
        config = _base_classification_config()
        override = ["feature_0", "feature_1", "feature_2"]

        results = run_ml_analysis(
            test_anndata, ml_config=config, feature_names_override=override
        )

        assert results["n_features"] == 3
        assert results["feature_names"] == override

    def test_override_nonexistent_name_raises(self):
        test_anndata = _make_test_anndata()
        config = _base_classification_config()

        with pytest.raises(ValueError, match="NONEXISTENT"):
            run_ml_analysis(
                test_anndata,
                ml_config=config,
                feature_names_override=["feature_0", "NONEXISTENT"],
            )


# ---------------------------------------------------------------------------
# Tests: run_feature_subset_challenge
# ---------------------------------------------------------------------------


class TestRunFeatureSubsetChallenge:
    def test_returns_dataframe(self):
        test_anndata = _make_test_anndata()
        config = _base_classification_config()

        result_table = run_feature_subset_challenge(
            test_anndata,
            feature_subsets_dict={"All": None},
            ml_config=config,
        )

        assert isinstance(result_table, pd.DataFrame)

    def test_one_row_per_subset(self):
        test_anndata = _make_test_anndata(n_vars=6)
        config = _base_classification_config()
        subsets = {
            "All":     None,
            "Group_A": ["feature_0", "feature_1", "feature_2"],
            "Group_B": ["feature_3", "feature_4", "feature_5"],
        }

        result_table = run_feature_subset_challenge(
            test_anndata,
            feature_subsets_dict=subsets,
            ml_config=config,
        )

        assert len(result_table) == 3
        assert set(result_table["subset_name"]) == {"All", "Group_A", "Group_B"}

    def test_stored_in_uns(self):
        test_anndata = _make_test_anndata()
        config = _base_classification_config()

        run_feature_subset_challenge(
            test_anndata,
            feature_subsets_dict={"All": None},
            ml_config=config,
        )

        assert "ml_subset_challenge_results" in test_anndata.uns

    def test_trend_heterogeneity_singlemito_emits_warning(self):
        test_anndata = _make_test_anndata()
        config = _base_classification_config()
        config["strategy"] = "SingleMito"

        with warnings.catch_warnings(record=True) as caught_warnings:
            warnings.simplefilter("always")
            run_feature_subset_challenge(
                test_anndata,
                feature_subsets_dict={"All": None},
                ml_config=config,
                include_bags_trend_heterogeneity=True,
            )

        user_warnings = [w for w in caught_warnings if issubclass(w.category, UserWarning)]
        assert len(user_warnings) >= 1

    def test_expected_columns_in_result(self):
        test_anndata = _make_test_anndata()
        config = _base_classification_config()

        result_table = run_feature_subset_challenge(
            test_anndata,
            feature_subsets_dict={"All": None},
            ml_config=config,
        )

        for column in ["subset_name", "n_features", "primary_metric", "std"]:
            assert column in result_table.columns, f"Missing column: '{column}'"


# ---------------------------------------------------------------------------
# Tests: get_sfc_feature_subsets
# ---------------------------------------------------------------------------


class TestGetSfcFeatureSubsets:
    def _make_sfc_anndata(self) -> anndata.AnnData:
        channel_names = [
            "FSC-A", "FSC-H", "FSC-W",
            "SSC-A", "SSC-B-A",
            "UV1-A", "UV2-A",
            "V1-A", "V2-A",
            "B1-A",
            "YG1-A",
            "R1-A",
            "Time",
        ]
        n_obs = 10
        data_matrix = np.ones((n_obs, len(channel_names)), dtype=np.float32)
        obs_df = pd.DataFrame(index=[f"obs_{i}" for i in range(n_obs)])
        var_df = pd.DataFrame(index=channel_names)
        return anndata.AnnData(X=data_matrix, obs=obs_df, var=var_df)

    def test_returns_dict_with_morpho_and_spectral(self):
        sfc_anndata = self._make_sfc_anndata()
        subsets = get_sfc_feature_subsets(sfc_anndata)
        assert "Morpho" in subsets
        assert "Spectral" in subsets

    def test_fsc_ssc_in_morpho(self):
        sfc_anndata = self._make_sfc_anndata()
        subsets = get_sfc_feature_subsets(sfc_anndata)
        for channel in ["FSC-A", "FSC-H", "FSC-W", "SSC-A", "SSC-B-A"]:
            assert channel in subsets["Morpho"], f"'{channel}' should be in Morpho"

    def test_uv_v_b_in_spectral(self):
        sfc_anndata = self._make_sfc_anndata()
        subsets = get_sfc_feature_subsets(sfc_anndata)
        for channel in ["UV1-A", "UV2-A", "V1-A", "V2-A", "B1-A", "YG1-A", "R1-A"]:
            assert channel in subsets["Spectral"], f"'{channel}' should be in Spectral"

    def test_time_not_in_any_subset(self):
        sfc_anndata = self._make_sfc_anndata()
        subsets = get_sfc_feature_subsets(sfc_anndata)
        assert "Time" not in subsets["Morpho"]
        assert "Time" not in subsets["Spectral"]

    def test_no_channel_in_both_subsets(self):
        sfc_anndata = self._make_sfc_anndata()
        subsets = get_sfc_feature_subsets(sfc_anndata)
        overlap = set(subsets["Morpho"]) & set(subsets["Spectral"])
        assert len(overlap) == 0, f"Channels in both subsets: {overlap}"


# ---------------------------------------------------------------------------
# Tests: LOGO-consistent SHAP
# ---------------------------------------------------------------------------


class TestLogoShap:
    """Tests for the LOGO per-fold SHAP collection and normalisation."""

    def _make_logo_anndata(self) -> anndata.AnnData:
        """4 subjects × 30 obs each, binary classification target."""
        return _make_test_anndata(n_obs=120, n_subjects=4)

    def _logo_shap_config(self) -> dict:
        config = _base_classification_config()
        config["evaluation_strategy"] = "LOGO"
        config["compute_shap"] = True
        config["model_name"] = "RandomForest"
        config["model_params"] = {"n_estimators": 5, "max_depth": 2}
        return config

    def test_logo_shap_returns_importance_list_of_arrays(self):
        """shap_values must be a list of 1D arrays, each of length n_features."""
        test_anndata = self._make_logo_anndata()
        config = self._logo_shap_config()

        results = run_ml_analysis(test_anndata, ml_config=config)

        shap_values = results["shap_values"]
        assert shap_values is not None, "shap_values should not be None when compute_shap=True"
        assert isinstance(shap_values, list), "shap_values must be a list"
        n_features = test_anndata.n_vars
        for importance_vector in shap_values:
            assert isinstance(importance_vector, np.ndarray), (
                "Each entry in shap_values must be a numpy array"
            )
            assert importance_vector.shape == (n_features,), (
                f"Expected shape ({n_features},), got {importance_vector.shape}"
            )

    def test_logo_shap_importance_sums_approx_one(self):
        """Each averaged importance vector must sum to approximately 1 (normalised)."""
        test_anndata = self._make_logo_anndata()
        config = self._logo_shap_config()

        results = run_ml_analysis(test_anndata, ml_config=config)

        shap_values = results["shap_values"]
        assert shap_values is not None
        for importance_vector in shap_values:
            total = float(importance_vector.sum())
            assert abs(total - 1.0) < 0.05, (
                f"Importance vector should sum to ~1, got {total:.4f}"
            )

    def test_logo_shap_threshold_excludes_all_folds_when_impossible(self):
        """Setting threshold > 1 must exclude every fold — shap_values is None or empty."""
        test_anndata = self._make_logo_anndata()
        config = self._logo_shap_config()
        # Threshold above 1 is impossible for any fold — all folds must be skipped.
        config["shap_logo_min_fold_score"] = 1.1

        results = run_ml_analysis(test_anndata, ml_config=config)

        # When no folds pass the threshold, logo_shap_importance is None,
        # so shap_values stored in results must also be None.
        assert results["shap_values"] is None, (
            "shap_values must be None when all folds are excluded by the threshold"
        )

    def test_normalize_shap_to_importance_2d_input(self):
        """_normalize_shap_to_importance normalises a 2D array to one vector summing to 1."""
        rng = np.random.default_rng(7)
        shap_raw = rng.random((20, 5)).astype(np.float32)   # (n_samples, n_features)

        result = _normalize_shap_to_importance(shap_raw, n_features=5)

        assert isinstance(result, list)
        assert len(result) == 1
        assert result[0].shape == (5,)
        assert abs(result[0].sum() - 1.0) < 1e-5

    def test_normalize_shap_to_importance_list_binary(self):
        """Binary list input: uses class-1 slice and returns one normalised vector."""
        rng = np.random.default_rng(8)
        shap_raw = [rng.random((10, 4)), rng.random((10, 4))]

        result = _normalize_shap_to_importance(shap_raw, n_features=4)

        assert len(result) == 1
        assert result[0].shape == (4,)
        assert abs(result[0].sum() - 1.0) < 1e-5

    def test_normalize_shap_to_importance_list_multiclass(self):
        """Multi-class list input (3 classes): returns 3 normalised vectors."""
        rng = np.random.default_rng(9)
        shap_raw = [rng.random((10, 6)) for _ in range(3)]

        result = _normalize_shap_to_importance(shap_raw, n_features=6)

        assert len(result) == 3
        for vec in result:
            assert vec.shape == (6,)
            assert abs(vec.sum() - 1.0) < 1e-5


# ---------------------------------------------------------------------------
# Tests: rows explained by KernelExplainer in LOGO, and SHAP console text
# ---------------------------------------------------------------------------


class TestSampleShapEvaluationRows:
    """_sample_shap_evaluation_rows draws a reproducible random subset per fold."""

    def test_all_rows_kept_when_fold_is_small(self):
        positions = _sample_shap_evaluation_rows(n_rows=15, max_rows=20, random_state=42, fold_index=0)
        np.testing.assert_array_equal(positions, np.arange(15))

    def test_draw_is_sorted_unique_and_in_range(self):
        positions = _sample_shap_evaluation_rows(n_rows=2300, max_rows=20, random_state=42, fold_index=3)
        assert positions.shape == (20,)
        assert len(np.unique(positions)) == 20
        assert np.all(np.diff(positions) > 0)
        assert positions.min() >= 0 and positions.max() < 2300

    def test_draw_is_not_the_first_rows(self):
        positions = _sample_shap_evaluation_rows(n_rows=2300, max_rows=20, random_state=42, fold_index=0)
        assert not np.array_equal(positions, np.arange(20))

    def test_same_seed_and_fold_give_same_draw(self):
        first_draw = _sample_shap_evaluation_rows(n_rows=500, max_rows=20, random_state=7, fold_index=2)
        second_draw = _sample_shap_evaluation_rows(n_rows=500, max_rows=20, random_state=7, fold_index=2)
        np.testing.assert_array_equal(first_draw, second_draw)

    def test_fold_index_and_seed_change_the_draw(self):
        reference_draw = _sample_shap_evaluation_rows(n_rows=500, max_rows=20, random_state=7, fold_index=2)
        other_fold_draw = _sample_shap_evaluation_rows(n_rows=500, max_rows=20, random_state=7, fold_index=3)
        other_seed_draw = _sample_shap_evaluation_rows(n_rows=500, max_rows=20, random_state=8, fold_index=2)
        assert not np.array_equal(reference_draw, other_fold_draw)
        assert not np.array_equal(reference_draw, other_seed_draw)


class TestComputeShapValues:
    """_compute_shap_values: KernelExplainer estimates every feature and is seeded (ADR-027)."""

    @staticmethod
    def _linear_kernel_explainer(n_features: int = 30):
        """KernelExplainer on a fixed model in which every feature matters.

        The model is non-linear (feature interactions): for a purely linear model
        Kernel SHAP recovers the exact values whatever the coalitions drawn, so the
        seed would not change the result beyond floating-point rounding.
        """
        shap = pytest.importorskip("shap")
        random_generator = np.random.default_rng(0)
        background = random_generator.normal(size=(20, n_features))
        rows_to_explain = random_generator.normal(size=(3, n_features))
        weights = np.linspace(1.0, 2.0, n_features)

        def predict(feature_matrix: np.ndarray) -> np.ndarray:
            linear_part = feature_matrix @ weights
            interaction_part = feature_matrix[:, 0] * feature_matrix[:, 1] + np.sin(feature_matrix[:, 2] * feature_matrix[:, 3])
            return np.tanh(0.1 * linear_part) + interaction_part

        return shap.KernelExplainer(predict, background), rows_to_explain

    def test_every_feature_is_estimated(self):
        explainer, rows_to_explain = self._linear_kernel_explainer(n_features=30)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            shap_values = np.asarray(_compute_shap_values(explainer, "KernelExplainer", rows_to_explain, [42, 0]))
        non_zero_per_row = (np.abs(shap_values) > 1e-12).sum(axis=1)
        # shap's default l1_reg ("num_features(10)") would leave at most 10 non-zero values per row.
        assert (non_zero_per_row > 10).all(), non_zero_per_row

    def test_same_seed_same_values_other_seed_other_values(self):
        explainer, rows_to_explain = self._linear_kernel_explainer(n_features=30)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            first = np.asarray(_compute_shap_values(explainer, "KernelExplainer", rows_to_explain, [42, 1]))
            second = np.asarray(_compute_shap_values(explainer, "KernelExplainer", rows_to_explain, [42, 1]))
            other = np.asarray(_compute_shap_values(explainer, "KernelExplainer", rows_to_explain, [42, 2]))
        np.testing.assert_array_equal(first, second)
        assert not np.allclose(first, other, rtol=1e-6, atol=1e-9)

    def test_global_random_state_is_restored(self):
        explainer, rows_to_explain = self._linear_kernel_explainer(n_features=30)
        np.random.seed(123)
        expected_next = np.random.random(5)
        np.random.seed(123)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _compute_shap_values(explainer, "KernelExplainer", rows_to_explain, [42, 0])
        np.testing.assert_array_equal(np.random.random(5), expected_next)

    def test_exact_explainers_are_called_as_is(self):
        shap = pytest.importorskip("shap")
        random_generator = np.random.default_rng(1)
        feature_matrix = random_generator.normal(size=(60, 5))
        labels = (feature_matrix[:, 0] > 0).astype(int)
        model = LogisticRegression().fit(feature_matrix, labels)
        explainer = shap.LinearExplainer(model, feature_matrix)
        np.testing.assert_array_equal(
            np.asarray(_compute_shap_values(explainer, "LinearExplainer", feature_matrix[:4], [42, 0])),
            np.asarray(explainer.shap_values(feature_matrix[:4])),
        )

    def test_logo_mlp_shap_uses_every_feature_and_is_reproducible(self):
        pytest.importorskip("shap")
        test_anndata = _make_test_anndata(n_obs=160, n_vars=14, n_subjects=4)
        config = _base_regression_config()
        config["evaluation_strategy"] = "LOGO"
        config["compute_shap"] = True
        config["model_name"] = "MLP"
        config["model_params"] = {"hidden_layer_sizes": (4,), "max_iter": 50}
        runs = []
        for _ in range(2):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                runs.append(run_ml_analysis(test_anndata.copy(), ml_config=config))
        first_values = np.asarray(runs[0]["logo_shap_oof_values"][0])
        second_values = np.asarray(runs[1]["logo_shap_oof_values"][0])
        np.testing.assert_allclose(first_values, second_values, rtol=1e-5, atol=1e-8)
        assert ((np.abs(first_values) > 1e-12).sum(axis=1) > 10).any()


class TestLogoKernelShapRandomRows:
    """LOGO + KernelExplainer (MLP) explains random rows of each left-out subject."""

    def _run_logo_mlp_regression(self) -> tuple:
        pytest.importorskip("shap")
        test_anndata = _make_test_anndata(n_obs=160, n_vars=4, n_subjects=4)
        config = _base_regression_config()
        config["evaluation_strategy"] = "LOGO"
        config["compute_shap"] = True
        config["model_name"] = "MLP"
        config["model_params"] = {"hidden_layer_sizes": (4,), "max_iter": 50}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            results = run_ml_analysis(test_anndata, ml_config=config)
        return test_anndata, results

    def test_explained_rows_are_a_random_draw_with_matching_targets(self):
        test_anndata, results = self._run_logo_mlp_regression()
        explained_features = results["logo_shap_oof_features"]
        explained_targets = results["logo_shap_oof_conditions"]
        assert results["shap_explainer_type"] == "KernelExplainer"
        # 4 subjects × 40 rows: 20 rows explained per left-out subject.
        assert explained_features.shape == (80, 4)

        data_matrix = np.asarray(test_anndata.X)
        subject_ids = test_anndata.obs["subject_ID"].to_numpy()
        for fold_index, subject in enumerate(np.unique(subject_ids)):
            subject_rows = data_matrix[subject_ids == subject]
            fold_features = explained_features[fold_index * 20:(fold_index + 1) * 20]
            assert not np.array_equal(fold_features, subject_rows[:20]), (
                f"Subject {subject}: the first 20 rows were explained instead of a random draw"
            )
            # Every explained row belongs to the left-out subject.
            for explained_row in fold_features:
                assert np.any(np.all(subject_rows == explained_row, axis=1))

        # The stored target of each explained row is the target of that row.
        for explained_row, explained_target in zip(explained_features, explained_targets):
            row_position = int(np.flatnonzero(np.all(data_matrix == explained_row, axis=1))[0])
            assert float(explained_target) == float(test_anndata.obs["age"].iloc[row_position])

    def test_regression_console_explains_without_classes(self, capsys):
        self._run_logo_mlp_regression()
        console_output = " ".join(capsys.readouterr().out.split())
        assert "SHAP — what the following figures show and how they are computed" in console_output
        assert "KernelSHAP" in console_output
        assert "drawn at random without replacement" in console_output
        assert "pushes the predicted 'age' up" in console_output
        assert "Binary beeswarm" not in console_output


class TestShapConsoleExplanations:
    """Console text printed before the SHAP figures."""

    def test_method_block_tree_binary(self, capsys):
        _print_shap_method_block(
            model_name="RandomForest",
            task_type="classification",
            target_obs_column="age_group",
            class_names=["Old", "Young"],
            strategy="SingleMito",
            explained_samples_lines=["Sentence describing the explained samples."],
        )
        console_output = " ".join(capsys.readouterr().out.split())
        assert "RandomForest -> TreeExplainer" in console_output
        assert "TreeSHAP" in console_output
        assert "predicted probability of each class" in console_output
        assert "only class 'Young' is explained" in console_output
        assert "Class figures" not in console_output
        assert "Sentence describing the explained samples." in console_output

    def test_method_block_linear_multiclass(self, capsys):
        _print_shap_method_block(
            model_name="ElasticNet",
            task_type="classification",
            target_obs_column="age",
            class_names=["D00", "D05", "D10"],
            strategy="Bags",
            explained_samples_lines=[],
        )
        console_output = " ".join(capsys.readouterr().out.split())
        assert "LinearExplainer" in console_output
        assert "log-odds of each class" in console_output
        assert "one bag of mitochondria" in console_output
        assert "whatever their true class" in console_output

    def test_logo_samples_threshold_ignored_in_regression(self):
        config = _base_regression_config()
        config["shap_logo_min_fold_score"] = 0.7
        explained_lines = _describe_logo_shap_samples(
            ml_config=config,
            explainer_type="TreeExplainer",
            n_folds_total=12,
            n_folds_used=12,
            n_samples_explained=480,
        )
        explained_text = " ".join(explained_lines)
        assert "does not apply to regression" in explained_text
        assert "All samples of each left-out fold are explained (480 in total)" in explained_text

    def test_logo_samples_threshold_excludes_folds_in_classification(self):
        config = _base_classification_config()
        config["shap_logo_min_fold_score"] = 0.7
        explained_lines = _describe_logo_shap_samples(
            ml_config=config,
            explainer_type="KernelExplainer",
            n_folds_total=12,
            n_folds_used=9,
            n_samples_explained=180,
        )
        explained_text = " ".join(explained_lines)
        assert "9/12 folds used" in explained_text
        assert "accuracy < 0.7 are excluded" in explained_text
        assert "drawn at random" in explained_text

    def test_standard_cv_run_prints_method_block(self, capsys):
        pytest.importorskip("shap")
        test_anndata = _make_test_anndata()
        config = _base_classification_config()
        config["compute_shap"] = True
        run_ml_analysis(test_anndata, ml_config=config)
        console_output = " ".join(capsys.readouterr().out.split())
        assert "SHAP — what the following figures show and how they are computed" in console_output
        assert "StandardCV: SHAP does not use the cross-validation models" in console_output
        assert "[SHAP] Bar chart" in console_output
        assert "[SHAP] Beeswarm" in console_output


# ---------------------------------------------------------------------------
# Tests: _select_bag_features_pipeline
# ---------------------------------------------------------------------------


def _make_bag_matrix(
    n_bags: int = 60,
    n_features: int = 12,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, list]:
    """
    Build a synthetic bag matrix for feature selection tests.

    Returns (bag_matrix, bag_targets, feature_names).
    bag_matrix shape: (n_bags, n_features).
    bag_targets: alternating "Young" / "Old" labels.
    feature_names: ["f0__mean", "f0__std", ..., "f2__skew"] style names.
    """
    rng = np.random.default_rng(seed)
    bag_matrix = rng.random((n_bags, n_features)).astype(np.float32)
    bag_targets = np.array(["Young" if i % 2 == 0 else "Old" for i in range(n_bags)])
    n_base = n_features // 4
    stats = ["mean", "std", "median", "skew"]
    feature_names = [
        f"feat_{base}__{stat}"
        for base in range(n_base)
        for stat in stats
    ]
    return bag_matrix, bag_targets, feature_names


class TestSelectBagFeaturesPipeline:
    def test_empty_methods_returns_unchanged_matrix(self):
        bag_matrix, bag_targets, feature_names = _make_bag_matrix()

        filtered_matrix, filtered_names = _select_bag_features_pipeline(
            bag_matrix=bag_matrix,
            bag_targets=bag_targets,
            bag_feature_names=feature_names,
            methods=[],
            top_k=5,
            corr_threshold=0.95,
        )

        assert filtered_matrix.shape == bag_matrix.shape
        assert filtered_names == feature_names

    def test_high_variance_returns_top_k_features(self):
        bag_matrix, bag_targets, feature_names = _make_bag_matrix(n_features=12)

        filtered_matrix, filtered_names = _select_bag_features_pipeline(
            bag_matrix=bag_matrix,
            bag_targets=bag_targets,
            bag_feature_names=feature_names,
            methods=["HighVariance"],
            top_k=5,
            corr_threshold=0.95,
        )

        assert filtered_matrix.shape[1] == 5
        assert len(filtered_names) == 5
        assert filtered_matrix.shape[0] == bag_matrix.shape[0]

    def test_high_variance_top_k_larger_than_features_returns_all(self):
        """top_k larger than feature count → all features returned."""
        bag_matrix, bag_targets, feature_names = _make_bag_matrix(n_features=8)

        filtered_matrix, filtered_names = _select_bag_features_pipeline(
            bag_matrix=bag_matrix,
            bag_targets=bag_targets,
            bag_feature_names=feature_names,
            methods=["HighVariance"],
            top_k=100,
            corr_threshold=0.95,
        )

        assert filtered_matrix.shape[1] == 8

    def test_pca_loadings_returns_top_k_features(self):
        bag_matrix, bag_targets, feature_names = _make_bag_matrix(n_features=12)

        filtered_matrix, filtered_names = _select_bag_features_pipeline(
            bag_matrix=bag_matrix,
            bag_targets=bag_targets,
            bag_feature_names=feature_names,
            methods=["PCALoadings"],
            top_k=4,
            corr_threshold=0.95,
        )

        assert filtered_matrix.shape[1] == 4
        assert len(filtered_names) == 4

    def test_mim_classification_returns_top_k(self):
        bag_matrix, bag_targets, feature_names = _make_bag_matrix(n_features=8)

        filtered_matrix, filtered_names = _select_bag_features_pipeline(
            bag_matrix=bag_matrix,
            bag_targets=bag_targets,
            bag_feature_names=feature_names,
            methods=["MIM"],
            top_k=3,
            corr_threshold=0.95,
        )

        assert filtered_matrix.shape[1] == 3
        assert len(filtered_names) == 3

    def test_cmi_classification_returns_top_k(self):
        bag_matrix, bag_targets, feature_names = _make_bag_matrix(n_features=8)

        filtered_matrix, filtered_names = _select_bag_features_pipeline(
            bag_matrix=bag_matrix,
            bag_targets=bag_targets,
            bag_feature_names=feature_names,
            methods=["CMI"],
            top_k=3,
            corr_threshold=0.95,
        )

        assert filtered_matrix.shape[1] == 3

    def test_corr_filter_drops_perfectly_correlated_feature(self):
        """CorrFilter must remove a feature that is an exact copy of another."""
        rng = np.random.default_rng(1)
        n_bags = 60
        base_features = rng.random((n_bags, 3)).astype(np.float32)
        # Fourth column is a perfect copy of the first → correlation = 1.0.
        duplicate_column = base_features[:, 0:1]
        bag_matrix = np.hstack([base_features, duplicate_column])
        bag_targets = np.array(["A" if i % 2 == 0 else "B" for i in range(n_bags)])
        feature_names = ["f0", "f1", "f2", "f0_duplicate"]

        filtered_matrix, filtered_names = _select_bag_features_pipeline(
            bag_matrix=bag_matrix,
            bag_targets=bag_targets,
            bag_feature_names=feature_names,
            methods=["CorrFilter"],
            top_k=10,
            corr_threshold=0.95,
        )

        assert filtered_matrix.shape[1] == 3
        assert "f0_duplicate" not in filtered_names

    def test_sequential_pipeline_corr_then_high_variance(self):
        """CorrFilter runs first, HighVariance operates only on survivors."""
        rng = np.random.default_rng(2)
        n_bags = 60
        base = rng.random((n_bags, 3)).astype(np.float32)
        duplicate = base[:, 0:1]
        bag_matrix = np.hstack([base, duplicate])  # 4 columns, 1 duplicate
        bag_targets = np.array(["A" if i % 2 == 0 else "B" for i in range(n_bags)])
        feature_names = ["f0", "f1", "f2", "f0_dup"]

        # CorrFilter drops the duplicate → 3 features. HighVariance keeps top 2.
        filtered_matrix, filtered_names = _select_bag_features_pipeline(
            bag_matrix=bag_matrix,
            bag_targets=bag_targets,
            bag_feature_names=feature_names,
            methods=["CorrFilter", "HighVariance"],
            top_k=2,
            corr_threshold=0.95,
        )

        assert filtered_matrix.shape[1] == 2
        assert "f0_dup" not in filtered_names

    def test_order_matters_high_variance_then_corr(self):
        """Different method order → potentially different result (no error)."""
        bag_matrix, bag_targets, feature_names = _make_bag_matrix(n_features=12)

        result_a, names_a = _select_bag_features_pipeline(
            bag_matrix=bag_matrix,
            bag_targets=bag_targets,
            bag_feature_names=feature_names,
            methods=["CorrFilter", "HighVariance"],
            top_k=4,
            corr_threshold=0.95,
        )
        result_b, names_b = _select_bag_features_pipeline(
            bag_matrix=bag_matrix,
            bag_targets=bag_targets,
            bag_feature_names=feature_names,
            methods=["HighVariance", "CorrFilter"],
            top_k=4,
            corr_threshold=0.95,
        )

        # Both return valid matrices; order is allowed to differ.
        assert result_a.shape[0] == bag_matrix.shape[0]
        assert result_b.shape[0] == bag_matrix.shape[0]
        assert result_a.shape[1] <= 4
        assert result_b.shape[1] <= 4

    def test_returned_feature_names_are_subset_of_input(self):
        bag_matrix, bag_targets, feature_names = _make_bag_matrix(n_features=12)

        _, filtered_names = _select_bag_features_pipeline(
            bag_matrix=bag_matrix,
            bag_targets=bag_targets,
            bag_feature_names=feature_names,
            methods=["HighVariance"],
            top_k=5,
            corr_threshold=0.95,
        )

        for name in filtered_names:
            assert name in feature_names


# ---------------------------------------------------------------------------
# Tests: run_ml_analysis with post-bagging feature selection
# ---------------------------------------------------------------------------


class TestRunMlAnalysisWithBagFeatureSelection:
    def _bags_classification_config(self) -> dict:
        config = get_default_ml_config()
        config["task_type"] = "classification"
        config["target_obs_column"] = "age_group"
        config["subject_id_column"] = "subject_ID"
        config["strategy"] = "Bags"
        config["bags_per_subject"] = 5
        config["mitos_per_bag"] = 10
        config["bag_statistics"] = ["mean", "std"]
        config["model_name"] = "RandomForest"
        config["model_params"] = {"n_estimators": 5, "max_depth": 2}
        config["evaluation_strategy"] = "StandardCV"
        config["n_folds"] = 2
        config["compute_shap"] = False
        config["random_state"] = 0
        return config

    def test_no_post_bag_selection_runs_on_all_bag_features(self):
        """Empty bag_feature_selection_methods → model trained on all bag features."""
        test_anndata = _make_test_anndata(n_obs=120, n_vars=4)
        config = self._bags_classification_config()
        config["bag_feature_selection_methods"] = []

        results = run_ml_analysis(test_anndata, ml_config=config)

        # 4 features × 2 statistics = 8 bag features
        assert results["n_features"] == 8

    def test_high_variance_post_bag_selection_reduces_features(self):
        """HighVariance with top_k=3 → model trained on 3 features."""
        test_anndata = _make_test_anndata(n_obs=120, n_vars=4)
        config = self._bags_classification_config()
        config["bag_feature_selection_methods"] = ["HighVariance"]
        config["bag_feature_selection_top_k"] = 3

        results = run_ml_analysis(test_anndata, ml_config=config)

        assert results["n_features"] == 3

    def test_mim_post_bag_selection_uses_target_column(self):
        """MIM (supervised) runs without error using the configured target column."""
        test_anndata = _make_test_anndata(n_obs=120, n_vars=4)
        config = self._bags_classification_config()
        config["bag_feature_selection_methods"] = ["MIM"]
        config["bag_feature_selection_top_k"] = 4

        results = run_ml_analysis(test_anndata, ml_config=config)

        assert results["n_features"] == 4

    def test_pipeline_stored_in_uns(self):
        """Results including feature names are stored in .uns['ml_results']."""
        test_anndata = _make_test_anndata(n_obs=120, n_vars=4)
        config = self._bags_classification_config()
        config["bag_feature_selection_methods"] = ["HighVariance"]
        config["bag_feature_selection_top_k"] = 3

        run_ml_analysis(test_anndata, ml_config=config)

        assert "ml_results" in test_anndata.uns


# ---------------------------------------------------------------------------
# Shared fixture factory for LAVO tests
# ---------------------------------------------------------------------------


def _make_lavo_anndata(
    n_subjects_per_age: int = 3,
    ages: tuple = (0, 4, 8, 12),
    mitos_per_subject: int = 40,
    n_vars: int = 8,
) -> anndata.AnnData:
    """
    Build an AnnData for LAVO (Leave-All-Age-Value-Out) tests.

    Creates n_subjects_per_age subjects for each age in ages.
    .obs has: subject_ID (str), age (float — the LAVO grouping column).
    """
    n_subjects = n_subjects_per_age * len(ages)
    n_obs = n_subjects * mitos_per_subject

    rng = np.random.default_rng(99)
    data_matrix = rng.random((n_obs, n_vars)).astype(np.float32)

    subjects = [f"S{i:03d}" for i in range(n_subjects)]
    age_list = [float(a) for a in ages for _ in range(n_subjects_per_age)]
    subject_ids = np.repeat(subjects, mitos_per_subject)
    age_values = np.repeat(age_list, mitos_per_subject)

    obs_dataframe = pd.DataFrame(
        {"subject_ID": subject_ids, "age": age_values},
        index=[f"obs_{i}" for i in range(n_obs)],
    )
    var_dataframe = pd.DataFrame(
        {"is_non_analytical": [False] * n_vars},
        index=[f"feature_{i}" for i in range(n_vars)],
    )
    lavo_anndata = anndata.AnnData(X=data_matrix, obs=obs_dataframe, var=var_dataframe)
    lavo_anndata.uns[_ANALYSIS_CONFIG_KEY] = {"active_layer": None, "active_selection": None}
    return lavo_anndata


# ---------------------------------------------------------------------------
# Tests: LAVO (Leave-All-Age-Value-Out) evaluation strategy
# ---------------------------------------------------------------------------


class TestLavoEvaluation:
    """Tests for logo_group_by_column — the LAVO configuration key."""

    def _lavo_regression_config(self) -> dict:
        """Minimal regression config with LAVO enabled on the 'age' column."""
        config = get_default_ml_config()
        config["task_type"] = "regression"
        config["target_obs_column"] = "age"
        config["subject_id_column"] = "subject_ID"
        config["strategy"] = "SingleMito"
        config["model_name"] = "RandomForest"
        config["model_params"] = {"n_estimators": 5, "max_depth": 2}
        config["evaluation_strategy"] = "LOGO"
        config["logo_group_by_column"] = "age"
        config["compute_shap"] = False
        config["random_state"] = 42
        return config

    def test_lavo_n_folds_equals_n_unique_ages(self):
        """Number of folds must equal number of unique age values."""
        ages = (0, 4, 8, 12)
        lavo_anndata = _make_lavo_anndata(ages=ages)
        config = self._lavo_regression_config()

        results = run_ml_analysis(lavo_anndata, ml_config=config)

        assert len(results["cv_scores_r2"]) == len(ages)

    def test_lavo_subject_level_accumulation(self):
        """logo_subject_true must contain one entry per subject across all folds."""
        n_subjects_per_age = 3
        ages = (0, 4, 8)
        lavo_anndata = _make_lavo_anndata(n_subjects_per_age=n_subjects_per_age, ages=ages)
        config = self._lavo_regression_config()

        results = run_ml_analysis(lavo_anndata, ml_config=config)

        n_subjects_total = n_subjects_per_age * len(ages)
        assert len(results["logo_subject_true"]) == n_subjects_total
        assert len(results["logo_subject_pred"]) == n_subjects_total

    def test_lavo_none_gives_one_fold_per_subject(self):
        """logo_group_by_column=None must produce one fold per subject (standard LOGO)."""
        n_subjects = 5
        lavo_anndata = _make_lavo_anndata(n_subjects_per_age=1, ages=tuple(range(n_subjects)))
        config = self._lavo_regression_config()
        config["logo_group_by_column"] = None  # disable LAVO → standard LOGO

        results = run_ml_analysis(lavo_anndata, ml_config=config)

        assert len(results["cv_scores_r2"]) == n_subjects

    def test_lavo_invalid_column_raises_valueerror(self):
        """Non-existent logo_group_by_column must raise ValueError."""
        lavo_anndata = _make_lavo_anndata()
        config = self._lavo_regression_config()
        config["logo_group_by_column"] = "nonexistent_column"

        with pytest.raises(ValueError, match="nonexistent_column"):
            run_ml_analysis(lavo_anndata, ml_config=config)

    def test_lavo_with_bags_strategy(self):
        """LAVO must work when strategy='Bags' — fold count equals n_unique_ages."""
        ages = (0, 4, 8)
        lavo_anndata = _make_lavo_anndata(
            n_subjects_per_age=3, ages=ages, mitos_per_subject=60
        )
        config = self._lavo_regression_config()
        config["strategy"] = "Bags"
        config["bags_per_subject"] = 5
        config["mitos_per_bag"] = 10
        config["bag_statistics"] = ["mean", "std"]

        results = run_ml_analysis(lavo_anndata, ml_config=config)

        assert len(results["cv_scores_r2"]) == len(ages)

    def test_lavo_classification(self):
        """LAVO must work for classification — fold count equals n_unique_group_values.

        Uses 3 ages so each fold's training set still contains both classes
        (leaving one age out never leaves only a single class in training).
        """
        # ages 0 and 4 → "Young", age 8 → "Old"
        lavo_anndata = _make_lavo_anndata(n_subjects_per_age=3, ages=(0, 4, 8))
        lavo_anndata.obs["age_class"] = lavo_anndata.obs["age"].map(
            {0.0: "Young", 4.0: "Young", 8.0: "Old"}
        )
        config = get_default_ml_config()
        config["task_type"] = "classification"
        config["target_obs_column"] = "age_class"
        config["subject_id_column"] = "subject_ID"
        config["evaluation_strategy"] = "LOGO"
        config["logo_group_by_column"] = "age"
        config["model_name"] = "RandomForest"
        config["model_params"] = {"n_estimators": 5, "max_depth": 2}
        config["compute_shap"] = False

        results = run_ml_analysis(lavo_anndata, ml_config=config)

        assert len(results["cv_scores_accuracy"]) == 3  # 3 age groups → 3 folds

    def test_lavo_logo_group_by_column_echoed_in_results(self):
        """logo_group_by_column must be present in the returned results dict."""
        lavo_anndata = _make_lavo_anndata(ages=(0, 4))
        config = self._lavo_regression_config()

        results = run_ml_analysis(lavo_anndata, ml_config=config)

        assert results.get("logo_group_by_column") == "age"


# ---------------------------------------------------------------------------
# Tests: SHAP figures draw the top features only, plus the feature-group shares
# ---------------------------------------------------------------------------


@pytest.fixture
def figures_kept_open(monkeypatch):
    """Make plt.show a no-op so the last figure can be inspected; close all afterwards."""
    import matplotlib.pyplot as plt

    shown_figures = []
    monkeypatch.setattr(plt, "show", lambda *args, **kwargs: shown_figures.append(plt.gcf()))
    yield shown_figures
    plt.close("all")


class TestShapTopFeaturesDisplay:
    def test_beeswarm_draws_top_n_without_sum_row(self, figures_kept_open):
        pytest.importorskip("shap")
        rng = np.random.default_rng(0)
        n_features = 30
        # Feature j has |SHAP| = j + 1 exactly (random sign): the top 15 are features 15..29.
        shap_values = rng.choice([-1.0, 1.0], size=(60, n_features)) * (np.arange(n_features) + 1)
        feature_values = pd.DataFrame(
            rng.normal(size=(60, n_features)), columns=[f"F{j}" for j in range(n_features)]
        )

        _draw_shap_beeswarm(shap_values, feature_values, 15, "Test beeswarm")

        figure = figures_kept_open[-1]
        labels = [label.get_text() for label in figure.axes[0].get_yticklabels()]
        assert len(labels) == 15
        assert not any("Sum of" in label for label in labels)
        assert set(labels) == {f"F{j}" for j in range(15, 30)}
        assert "Top 15 of 30 features" in figure.get_suptitle()

    def test_beeswarm_with_fewer_features_than_max_display(self, figures_kept_open):
        pytest.importorskip("shap")
        rng = np.random.default_rng(1)
        feature_values = pd.DataFrame(rng.normal(size=(20, 6)), columns=[f"F{j}" for j in range(6)])

        _draw_shap_beeswarm(rng.normal(size=(20, 6)), feature_values, 15, "Test beeswarm")

        figure = figures_kept_open[-1]
        assert len(figure.axes[0].get_yticklabels()) == 6
        assert "All 6 features" in figure.get_suptitle()

    def test_logo_bar_draws_top_n_without_sum_bar(self, figures_kept_open):
        importance = np.linspace(0.01, 0.2, 20)
        names = [f"F{j}" for j in range(20)]

        _plot_logo_shap_bar(
            averaged_importance=[importance], feature_names=names, n_folds_used=3,
            class_names=["Old", "Young"], model_name="RandomForest",
            target_obs_column="age_group", max_display=5,
        )

        axis = figures_kept_open[-1].axes[0]
        labels = [label.get_text() for label in axis.get_yticklabels()]
        assert len(axis.patches) == 5
        assert not any("Sum of" in label for label in labels)
        # barh draws bottom to top: the most important feature is the last label.
        assert labels[-1] == "F19"
        assert "top 5 of 20 features" in axis.get_title()

    def test_waterfall_draws_top_n_and_reports_the_rest(self, figures_kept_open):
        shap_values = np.array([0.5, -0.4, 0.3, 0.02, -0.01, 0.01])
        names = [f"F{j}" for j in range(6)]

        _draw_shap_waterfall(
            sample_shap_values=shap_values, base_value=0.2,
            sample_feature_values=np.arange(6, dtype=float), feature_names=names,
            max_display=3, title="Test waterfall",
        )

        figure = figures_kept_open[-1]
        labels = [label.get_text() for label in figure.axes[0].get_yticklabels()]
        assert len(labels) == 3
        assert not any("other features" in label for label in labels)
        assert {label.split(" = ")[0] for label in labels} == {"F0", "F1", "F2"}
        footnote = " ".join(text.get_text() for text in figure.texts)
        # The 3 features not drawn add 0.02 - 0.01 + 0.01 = +0.02.
        assert "the other 3 features add +0.02 together" in footnote


def _make_tem_named_anndata(n_subjects: int = 4) -> anndata.AnnData:
    """Test AnnData whose 8 features carry TEM names from two categories (Size, Shape)."""
    test_anndata = _make_test_anndata(n_obs=120, n_vars=8, n_subjects=n_subjects)
    test_anndata.var_names = [
        "Mito_Area", "Mito_Perimeter", "AreaPerimeter_Ratio", "Mito_Feret_Diameter",
        "Mito_Circularity", "Mito_Roundness", "Mito_Solidity", "Mito_AR",
    ]
    return test_anndata


class TestShapGroupSharesInResults:
    def test_standard_cv_returns_group_shares_with_class_rows(self, figures_kept_open):
        pytest.importorskip("shap")
        config = _base_classification_config()
        config["compute_shap"] = True

        results = run_ml_analysis(_make_tem_named_anndata(), ml_config=config)

        shares = results["shap_group_shares"]
        assert isinstance(shares, pd.DataFrame)
        assert {"True class: Old", "True class: Young"} <= set(shares["row"])
        assert set(shares["group"]) == {"Size", "Shape"}

    def test_logo_returns_group_shares(self, figures_kept_open):
        pytest.importorskip("shap")
        config = _base_classification_config()
        config["compute_shap"] = True
        config["evaluation_strategy"] = "LOGO"
        config["model_params"] = {"n_estimators": 5, "max_depth": 2}

        results = run_ml_analysis(_make_tem_named_anndata(), ml_config=config)

        shares = results["shap_group_shares"]
        assert isinstance(shares, pd.DataFrame)
        assert {"True class: Old", "True class: Young"} <= set(shares["row"])

    def test_compute_shap_false_has_no_group_shares(self):
        config = _base_classification_config()
        config["compute_shap"] = False

        results = run_ml_analysis(_make_test_anndata(), ml_config=config)

        assert results["shap_group_shares"] is None

    def test_shap_max_display_sets_the_number_of_features_drawn(self, figures_kept_open):
        pytest.importorskip("shap")
        config = _base_classification_config()
        config["compute_shap"] = True
        config["shap_max_display"] = 4

        run_ml_analysis(_make_tem_named_anndata(), ml_config=config)

        titles = [figure.get_suptitle() for figure in figures_kept_open]
        assert any("Top 4 of 8 features" in title for title in titles)
        assert not any("Sum of" in title for title in titles)


# ---------------------------------------------------------------------------
# Tests: multiclass SHAP views (ADR-026) — no signed mean over classes, stacked
# bar, expected class rank for ordered classes, Spearman direction in labels.
# Synthetic data only.
# ---------------------------------------------------------------------------


import mito_marker.analysis.ml_pipeline as ml_pipeline_module  # noqa: E402
from mito_marker.analysis.ml_pipeline import _extract_shap_as_class_arrays  # noqa: E402

_SMALL_MLP_PARAMS = {"hidden_layer_sizes": (16,), "max_iter": 500}


def _three_class_matrix(n_samples: int = 150, n_features: int = 5, seed: int = 0):
    """Features + ordered integer classes 0 < 1 < 2 driven by features 0 and 1."""
    rng = np.random.default_rng(seed)
    feature_matrix = rng.normal(size=(n_samples, n_features))
    class_score = feature_matrix[:, 0] + 0.5 * feature_matrix[:, 1]
    return feature_matrix, np.digitize(class_score, [-0.5, 0.5])


def _fit_quietly(model, feature_matrix: np.ndarray, labels: np.ndarray):
    """Fit a model, hiding convergence warnings of the small test MLP."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(feature_matrix, labels)
    return model


def _make_three_class_anndata() -> anndata.AnnData:
    """6 subjects × 30 obs, age_group Young / Middle / Old (2 subjects each), feature_0 follows age."""
    test_anndata = _make_test_anndata(n_obs=180, n_vars=5, n_subjects=6)
    subject_ids = test_anndata.obs["subject_ID"].to_numpy()
    class_by_subject = {"S00": "Young", "S01": "Young", "S02": "Middle", "S03": "Middle",
                        "S04": "Old", "S05": "Old"}
    age_group = np.array([class_by_subject[subject] for subject in subject_ids])
    test_anndata.obs["age_group"] = age_group
    shift = np.select([age_group == "Young", age_group == "Middle"], [0.0, 1.0], default=2.0)
    test_anndata.X[:, 0] = test_anndata.X[:, 0] + shift.astype(np.float32)
    return test_anndata


def _sum_zero_class_arrays(n_samples: int = 40, n_features: int = 6, seed: int = 3):
    """Three SHAP-like arrays that add up to 0 over the classes, like probability SHAP values."""
    rng = np.random.default_rng(seed)
    first, second = rng.normal(size=(2, n_samples, n_features))
    return [first, second, -(first + second)]


@pytest.fixture
def recorded_beeswarms(monkeypatch):
    """Replace _draw_shap_beeswarm by a recorder: one dict per beeswarm the code asks for."""
    calls = []

    def record(sv, feature_df, max_display, title, show_direction=False, x_label=None):
        calls.append({
            "sv": np.asarray(sv), "title": title,
            "show_direction": show_direction, "x_label": x_label,
        })

    monkeypatch.setattr(ml_pipeline_module, "_draw_shap_beeswarm", record)
    return calls


class TestMulticlassShapSumsToZero:
    @pytest.mark.parametrize("model_name", ["MLP", "RandomForest"])
    def test_probability_shap_adds_up_to_zero_over_classes(self, model_name):
        """Why there is no signed global beeswarm: its values are all 0 for probabilities."""
        pytest.importorskip("shap")
        feature_matrix, labels = _three_class_matrix()
        model = _fit_quietly(
            _build_model(model_name, "classification", _SMALL_MLP_PARAMS if model_name == "MLP"
                         else {"n_estimators": 20}, 0),
            feature_matrix, labels,
        )
        explainer, _ = _build_fold_shap_explainer(model, model_name, feature_matrix, "classification")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            class_arrays = _extract_shap_as_class_arrays(explainer.shap_values(feature_matrix[:10]))

        assert _shap_output_is_probability(model_name, "classification")
        assert len(class_arrays) == 3
        # 5 features: KernelSHAP keeps every feature (its default keeps at most 10),
        # so the estimates are exact Shapley values and their sum is 0 to rounding.
        np.testing.assert_allclose(np.sum(class_arrays, axis=0), 0.0, atol=1e-8)
        assert np.abs(class_arrays[0]).max() > 1e-3

    @pytest.mark.parametrize("model_name", ["XGBoost", "GradientBoosting", "ElasticNet"])
    def test_log_odds_models_are_not_probability_outputs(self, model_name):
        assert not _shap_output_is_probability(model_name, "classification")

    def test_regression_is_not_a_probability_output(self):
        assert not _shap_output_is_probability("MLP", "regression")


class TestNoSignedGlobalBeeswarm:
    _CLASS_NAMES = ["Middle", "Old", "Young"]   # model order (sorted)

    def _draw(self, oof_shap, class_order=None, model_name="MLP", task_type="classification",
              class_names=None):
        n_features = oof_shap[0].shape[1]
        _draw_logo_shap_beeswarm(
            oof_shap=oof_shap,
            oof_features=np.random.default_rng(0).normal(size=oof_shap[0].shape),
            feature_names=[f"F{j}" for j in range(n_features)],
            n_folds_used=4,
            class_names=self._CLASS_NAMES if class_names is None else class_names,
            model_name=model_name,
            target_obs_column="age_group",
            task_type=task_type,
            class_order=class_order,
        )

    def test_logo_multiclass_draws_one_beeswarm_per_class_only(self, recorded_beeswarms):
        class_arrays = _sum_zero_class_arrays()

        self._draw(class_arrays)

        assert len(recorded_beeswarms) == 3
        assert [call["title"].split("\n")[0] for call in recorded_beeswarms] == [
            "SHAP Beeswarm — Target class: Middle",
            "SHAP Beeswarm — Target class: Old",
            "SHAP Beeswarm — Target class: Young",
        ]
        assert not any("Global" in call["title"] for call in recorded_beeswarms)
        signed_mean = np.mean(np.stack(class_arrays), axis=0)
        assert not any(np.allclose(call["sv"], signed_mean) for call in recorded_beeswarms)
        assert all(call["show_direction"] for call in recorded_beeswarms)

    def test_logo_ordered_classes_add_the_expected_rank_first(self, recorded_beeswarms):
        class_arrays = _sum_zero_class_arrays()

        self._draw(class_arrays, class_order=["Young", "Middle", "Old"])

        assert len(recorded_beeswarms) == 4
        first_call = recorded_beeswarms[0]
        assert first_call["title"].startswith("SHAP Beeswarm — Expected class rank (Young < Middle < Old)")
        assert "higher class" in first_call["x_label"]
        # Model order Middle, Old, Young -> ranks 1, 2, 0.
        np.testing.assert_allclose(first_call["sv"], 1 * class_arrays[0] + 2 * class_arrays[1])
        # The class beeswarms follow the class order.
        assert [call["title"].split("\n")[0] for call in recorded_beeswarms[1:]] == [
            "SHAP Beeswarm — Target class: Young",
            "SHAP Beeswarm — Target class: Middle",
            "SHAP Beeswarm — Target class: Old",
        ]

    def test_logo_log_odds_model_gets_no_expected_rank(self, recorded_beeswarms):
        self._draw(_sum_zero_class_arrays(), class_order=["Young", "Middle", "Old"],
                   model_name="ElasticNet")

        assert len(recorded_beeswarms) == 3
        assert not any("Expected class rank" in call["title"] for call in recorded_beeswarms)

    def test_logo_binary_unchanged(self, recorded_beeswarms):
        binary_array = np.random.default_rng(1).normal(size=(30, 4))

        self._draw([binary_array], class_order=["Young", "Old"], class_names=["Old", "Young"])

        assert len(recorded_beeswarms) == 1
        assert recorded_beeswarms[0]["title"].startswith("Class: Young")
        assert recorded_beeswarms[0]["show_direction"] is False
        np.testing.assert_array_equal(recorded_beeswarms[0]["sv"], binary_array)

    def test_logo_regression_unchanged(self, recorded_beeswarms):
        regression_array = np.random.default_rng(2).normal(size=(30, 4))

        self._draw([regression_array], model_name="RandomForest", task_type="regression",
                   class_names=[])

        assert len(recorded_beeswarms) == 1
        assert recorded_beeswarms[0]["title"].startswith("Predicted: age_group")
        assert recorded_beeswarms[0]["show_direction"] is False


class TestRunShapMulticlass:
    def _run(self, model_name, class_order=None, task_type="classification", n_classes=3):
        feature_matrix, labels = _three_class_matrix(n_samples=180)
        if task_type == "regression":
            labels = feature_matrix[:, 0] * 2.0
        elif n_classes == 2:
            labels = (labels > 0).astype(int)
        model_params = _SMALL_MLP_PARAMS if model_name == "MLP" else (
            {"n_estimators": 20} if model_name == "RandomForest" else {}
        )
        model = _fit_quietly(_build_model(model_name, task_type, model_params, 0),
                             feature_matrix[:120], labels[:120])
        config = get_default_ml_config()
        config.update({"task_type": task_type, "model_name": model_name,
                       "shap_class_order": class_order})
        class_names = (
            {3: ["Low", "Mid", "High"], 2: ["Low", "High"]}[n_classes]
            if task_type == "classification" else None
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return _run_shap(
                model=model, model_name=model_name,
                X_train=feature_matrix[:120], X_test=feature_matrix[120:],
                feature_names=[f"F{j}" for j in range(feature_matrix.shape[1])],
                ml_config=config, class_names=class_names,
                evaluation_strategy="StandardCV", target_obs_column="age_group",
            )

    @pytest.mark.parametrize("model_name", ["MLP", "RandomForest"])
    def test_no_signed_global_beeswarm(self, model_name, recorded_beeswarms, figures_kept_open):
        pytest.importorskip("shap")
        self._run(model_name)

        assert len(recorded_beeswarms) == 3
        assert all("Target class" in call["title"] for call in recorded_beeswarms)
        assert not any("Global" in call["title"] for call in recorded_beeswarms)

    @pytest.mark.parametrize("model_name", ["MLP", "RandomForest"])
    def test_expected_rank_is_additive(self, model_name, recorded_beeswarms, figures_kept_open, capsys):
        pytest.importorskip("shap")
        self._run(model_name, class_order=["Low", "Mid", "High"])

        assert len(recorded_beeswarms) == 4
        assert "Expected class rank (Low < Mid < High)" in recorded_beeswarms[0]["title"]
        console_output = " ".join(capsys.readouterr().out.split())
        assert "Expected-rank check" in console_output
        largest_gap = float(console_output.split("largest difference ")[1].split(" ")[0])
        assert largest_gap < 1e-8

    def test_log_odds_model_draws_no_expected_rank(self, recorded_beeswarms, figures_kept_open, capsys):
        pytest.importorskip("shap")
        self._run("ElasticNet", class_order=["Low", "Mid", "High"])

        assert len(recorded_beeswarms) == 3
        console_output = " ".join(capsys.readouterr().out.split())
        assert "not drawn: ElasticNet is explained on the log-odds scale" in console_output

    def test_stacked_bar_is_drawn(self, figures_kept_open):
        pytest.importorskip("shap")
        self._run("RandomForest", class_order=["Low", "Mid", "High"])

        bar_figure = next(figure for figure in figures_kept_open if "All classes" in figure.get_suptitle())
        legend_texts = [text.get_text() for text in bar_figure.axes[0].get_legend().get_texts()]
        assert legend_texts == ["Low", "Mid", "High"]

    def test_binary_unchanged(self, recorded_beeswarms, figures_kept_open):
        pytest.importorskip("shap")
        self._run("RandomForest", n_classes=2, class_order=["Low", "High"])

        assert len(recorded_beeswarms) == 1
        assert "Target class: High" in recorded_beeswarms[0]["title"]
        assert recorded_beeswarms[0]["show_direction"] is False

    def test_regression_unchanged(self, recorded_beeswarms, figures_kept_open):
        pytest.importorskip("shap")
        self._run("RandomForest", task_type="regression")

        assert len(recorded_beeswarms) == 1
        assert recorded_beeswarms[0]["show_direction"] is False


class TestExpectedClassRank:
    def test_rank_weighted_sum_and_additivity(self):
        pytest.importorskip("shap")
        feature_matrix, labels = _three_class_matrix()
        text_labels = np.array(["Low", "Mid", "High"])[labels]
        model = _fit_quietly(
            _build_model("MLP", "classification", _SMALL_MLP_PARAMS, 0), feature_matrix, text_labels
        )
        model_class_names = [str(name) for name in model.classes_]     # High, Low, Mid
        ranks = _expected_rank_class_ranks(["Low", "Mid", "High"], model_class_names, True)
        np.testing.assert_array_equal(ranks, [2.0, 0.0, 1.0])

        explainer, _ = _build_fold_shap_explainer(model, "MLP", feature_matrix, "classification")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            class_arrays = _extract_shap_as_class_arrays(explainer.shap_values(feature_matrix[:15]))
        expected_rank_shap = _weight_by_class_rank(class_arrays, ranks)

        # phi_E = sum_k rank_k x phi_k
        np.testing.assert_allclose(expected_rank_shap, 2 * class_arrays[0] + 1 * class_arrays[2])
        # Additivity: base_E + sum_j phi_E = predicted expected rank.
        expected_rank_base = _weight_by_class_rank(list(explainer.expected_value), ranks)
        predicted_expected_rank = model.predict_proba(feature_matrix[:15]) @ ranks
        np.testing.assert_allclose(
            expected_rank_base + expected_rank_shap.sum(axis=1), predicted_expected_rank, atol=1e-8
        )
        # Exact SHAP values add up to 0 over classes: shifting every rank by 1 leaves phi_E unchanged.
        np.testing.assert_allclose(_weight_by_class_rank(class_arrays, ranks + 1.0), expected_rank_shap,
                                   atol=1e-8)

    def test_no_ranks_for_log_odds_binary_or_no_order(self):
        names = ["Middle", "Old", "Young"]
        assert _expected_rank_class_ranks(["Young", "Middle", "Old"], names, False) is None
        assert _expected_rank_class_ranks(None, names, True) is None
        assert _expected_rank_class_ranks(["Young", "Old"], ["Old", "Young"], True) is None

    def test_display_order(self):
        assert _class_display_order(["Young", "Middle", "Old"], ["Middle", "Old", "Young"]) == [2, 0, 1]
        assert _class_display_order(None, ["Middle", "Old", "Young"]) == [0, 1, 2]
        # Integer classes are compared as text.
        assert _class_display_order([3, 1, 2], ["1", "2", "3"]) == [2, 0, 1]


class TestInvalidClassOrder:
    def test_missing_class(self):
        with pytest.raises(ValueError, match=r"Missing\s+: \['Middle'\]"):
            _validate_shap_class_order(["Young", "Old"], ["Middle", "Old", "Young"])

    def test_unknown_class_lists_both(self):
        with pytest.raises(ValueError) as raised:
            _validate_shap_class_order(["Young", "Middle", "Olde"], ["Middle", "Old", "Young"])
        message = str(raised.value)
        assert "Not a class      : ['Olde']" in message
        assert "Missing          : ['Old']" in message
        assert "Target classes   : ['Middle', 'Old', 'Young']" in message

    def test_class_named_twice(self):
        with pytest.raises(ValueError, match="Named twice"):
            _validate_shap_class_order(["Young", "Old", "Old", "Middle"], ["Middle", "Old", "Young"])

    def test_run_ml_analysis_stops_before_training(self, capsys):
        config = _base_classification_config()
        config["compute_shap"] = True
        config["shap_class_order"] = ["Young", "Middle", "Olde"]

        with pytest.raises(ValueError, match="shap_class_order"):
            run_ml_analysis(_make_three_class_anndata(), ml_config=config)

        assert "Training model" not in capsys.readouterr().out


class TestSpearmanDirection:
    def test_sign_on_monotone_features(self):
        rng = np.random.default_rng(0)
        feature_values = rng.normal(size=(50, 4))
        feature_values[:, 3] = 7.0                               # constant feature
        shap_matrix = np.column_stack([
            2.0 * feature_values[:, 0],                          # increasing
            -feature_values[:, 1] ** 3,                          # decreasing, non-linear
            rng.normal(size=50),                                 # unrelated
            rng.normal(size=50),
        ])

        correlations = _spearman_by_feature(shap_matrix, feature_values)

        assert correlations[0] == pytest.approx(1.0)
        assert correlations[1] == pytest.approx(-1.0)
        from scipy.stats import spearmanr
        assert correlations[2] == pytest.approx(spearmanr(feature_values[:, 2], shap_matrix[:, 2]).statistic)
        assert np.isnan(correlations[3])

    def test_constant_shap_gives_nan(self):
        feature_values = np.arange(20, dtype=float).reshape(10, 2)
        assert np.isnan(_spearman_by_feature(np.zeros((10, 2)), feature_values)).all()

    def test_labels(self):
        assert _label_with_direction("FSC-A__mean", 0.8123) == "FSC-A__mean (ρ +0.81)"
        assert _label_with_direction("FSC-A__mean", -0.456) == "FSC-A__mean (ρ -0.46)"
        assert _label_with_direction("FSC-A__mean", -0.001) == "FSC-A__mean (ρ +0.00)"
        assert _label_with_direction("FSC-A__mean", float("nan")) == "FSC-A__mean (ρ n/a)"

    def test_beeswarm_labels_carry_the_direction(self, figures_kept_open):
        pytest.importorskip("shap")
        rng = np.random.default_rng(4)
        feature_values = pd.DataFrame(rng.normal(size=(40, 3)), columns=["F0", "F1", "F2"])
        shap_matrix = np.column_stack([3.0 * feature_values["F0"], -feature_values["F1"],
                                       np.zeros(40)])

        _draw_shap_beeswarm(shap_matrix, feature_values, 15, "Test beeswarm", show_direction=True,
                            x_label="Custom axis")

        axis = figures_kept_open[-1].axes[0]
        labels = {label.get_text() for label in axis.get_yticklabels()}
        assert {"F0 (ρ +1.00)", "F1 (ρ -1.00)", "F2 (ρ n/a)"} == labels
        assert axis.get_xlabel() == "Custom axis"
        # The caller's DataFrame keeps its plain names.
        assert list(feature_values.columns) == ["F0", "F1", "F2"]


class TestLogoStackedBar:
    _IMPORTANCE = [
        np.array([0.40, 0.30, 0.10, 0.10, 0.05, 0.05]),   # Middle
        np.array([0.10, 0.20, 0.40, 0.10, 0.10, 0.10]),   # Old
        np.array([0.30, 0.10, 0.10, 0.30, 0.10, 0.10]),   # Young
    ]

    def _plot(self, show_per_class=False, class_order=None):
        _plot_logo_shap_bar(
            averaged_importance=self._IMPORTANCE, feature_names=[f"F{j}" for j in range(6)],
            n_folds_used=4, class_names=["Middle", "Old", "Young"], model_name="MLP",
            target_obs_column="age_group", max_display=4, show_per_class=show_per_class,
            class_order=class_order,
        )

    def test_stacked_segments_add_up_to_the_mean_over_classes(self, figures_kept_open):
        self._plot(class_order=["Young", "Middle", "Old"])

        assert len(figures_kept_open) == 1
        axis = figures_kept_open[0].axes[0]
        assert len(axis.patches) == 4 * 3
        legend_texts = [text.get_text() for text in axis.get_legend().get_texts()]
        assert legend_texts == ["Young", "Middle", "Old"]
        assert "All classes (stacked: Young, Middle, Old)" in axis.get_title()
        # Right edge of each bar = mean importance over classes, top 4 features.
        right_edges = {}
        for patch in axis.patches:
            row = round(patch.get_y() + patch.get_height() / 2, 6)
            right_edges[row] = max(right_edges.get(row, 0.0), patch.get_x() + patch.get_width())
        mean_importance = np.mean(np.stack(self._IMPORTANCE), axis=0)
        np.testing.assert_allclose(sorted(right_edges.values()), sorted(np.sort(mean_importance)[-4:]))

    def test_per_class_charts_follow_shap_per_class_plots(self, figures_kept_open):
        self._plot(show_per_class=True)

        assert len(figures_kept_open) == 1 + 3


class TestMethodBlockMulticlass:
    def _block_text(self, capsys, model_name, class_order=None):
        _print_shap_method_block(
            model_name=model_name, task_type="classification", target_obs_column="age_group",
            class_names=["Middle", "Old", "Young"], strategy="Bags", explained_samples_lines=[],
            class_order=class_order,
        )
        return " ".join(capsys.readouterr().out.split())

    def test_probability_model_explains_the_zero_sum(self, capsys):
        console_output = self._block_text(capsys, "MLP")
        assert "No global beeswarm" in console_output
        assert "add up to 0 over the classes" in console_output
        assert "'Global' figures average the classes" not in console_output

    def test_log_odds_model_explains_the_missing_reference(self, capsys):
        console_output = self._block_text(capsys, "XGBoost")
        assert "share no common reference" in console_output

    def test_expected_rank_paragraph(self, capsys):
        console_output = self._block_text(capsys, "RandomForest", class_order=["Young", "Middle", "Old"])
        assert "classes ordered Young < Middle < Old" in console_output
        console_output = self._block_text(capsys, "ElasticNet", class_order=["Young", "Middle", "Old"])
        assert "not drawn: ElasticNet is explained on the log-odds scale" in console_output


class TestRunMlAnalysisOrderedClasses:
    @pytest.mark.parametrize("evaluation_strategy", ["StandardCV", "LOGO"])
    def test_expected_rank_drawn_end_to_end(self, evaluation_strategy, recorded_beeswarms,
                                            figures_kept_open):
        pytest.importorskip("shap")
        config = _base_classification_config()
        config["compute_shap"] = True
        config["evaluation_strategy"] = evaluation_strategy
        config["model_params"] = {"n_estimators": 10, "max_depth": 3}
        config["shap_class_order"] = ["Young", "Middle", "Old"]

        run_ml_analysis(_make_three_class_anndata(), ml_config=config)

        titles = [call["title"].split("\n")[0] for call in recorded_beeswarms]
        assert titles == [
            "SHAP Beeswarm — Expected class rank (Young < Middle < Old)",
            "SHAP Beeswarm — Target class: Young",
            "SHAP Beeswarm — Target class: Middle",
            "SHAP Beeswarm — Target class: Old",
        ]
