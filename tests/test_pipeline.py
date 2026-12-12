from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.exceptions import NotFittedError

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pipeline import DiabetesModelPipeline, PhysiologicalZeroReplacer


DATA_PATH = PROJECT_ROOT / "Diabetes Prediction" / "diabetes.csv"


def _make_synthetic_dataset(n_per_class: int = 20, seed: int = 0):
    rng = np.random.default_rng(seed)
    neg = pd.DataFrame(
        {
            "Pregnancies": rng.integers(0, 4, size=n_per_class),
            "Glucose": rng.uniform(75, 115, size=n_per_class),
            "BloodPressure": rng.uniform(60, 80, size=n_per_class),
            "SkinThickness": rng.uniform(15, 30, size=n_per_class),
            "Insulin": rng.uniform(40, 110, size=n_per_class),
            "BMI": rng.uniform(20, 28, size=n_per_class),
            "DiabetesPedigreeFunction": rng.uniform(0.1, 0.5, size=n_per_class),
            "Age": rng.integers(21, 38, size=n_per_class),
        }
    )
    pos = pd.DataFrame(
        {
            "Pregnancies": rng.integers(2, 10, size=n_per_class),
            "Glucose": rng.uniform(140, 195, size=n_per_class),
            "BloodPressure": rng.uniform(75, 105, size=n_per_class),
            "SkinThickness": rng.uniform(25, 45, size=n_per_class),
            "Insulin": rng.uniform(150, 320, size=n_per_class),
            "BMI": rng.uniform(30, 45, size=n_per_class),
            "DiabetesPedigreeFunction": rng.uniform(0.5, 1.5, size=n_per_class),
            "Age": rng.integers(35, 65, size=n_per_class),
        }
    )
    X = pd.concat([neg, pos], ignore_index=True)
    y = pd.Series([0] * n_per_class + [1] * n_per_class, name="Outcome")
    return X, y


class TestPhysiologicalZeroReplacer:
    def test_replaces_only_target_columns_on_dataframe(self):
        X, _ = _make_synthetic_dataset(n_per_class=4)
        X.loc[0, "Pregnancies"] = 0
        X.loc[0, "Glucose"] = 0
        X.loc[1, "Insulin"] = 0.0

        replacer = PhysiologicalZeroReplacer(
            columns=DiabetesModelPipeline.PHYSIOLOGICAL_ZERO_COLUMNS
        )
        out = replacer.fit_transform(X)

        assert out.loc[0, "Pregnancies"] == 0.0
        assert np.isnan(out.loc[0, "Glucose"])
        assert np.isnan(out.loc[1, "Insulin"])
        # Input DataFrame must not be mutated in place
        assert X.loc[0, "Glucose"] == 0

    def test_handles_reordered_columns_and_clone(self):
        X, _ = _make_synthetic_dataset(n_per_class=4)
        X.loc[0, "BMI"] = 0
        replacer = PhysiologicalZeroReplacer(columns=["BMI", "Glucose"])
        replacer.fit(X)

        cloned = clone(replacer)
        cloned.fit(X)

        reordered = X[list(reversed(X.columns))]
        out = cloned.transform(reordered)
        assert list(out.columns) == list(X.columns)
        assert np.isnan(out.loc[0, "BMI"])

    def test_numpy_array_integer_indices_and_validation(self):
        arr = np.array([[0.0, 100.0, 0.0], [2.0, 0.0, 30.0]])
        replacer = PhysiologicalZeroReplacer(columns=[1, 2])
        out = replacer.fit_transform(arr)
        assert out[0, 0] == 0.0
        assert np.isnan(out[0, 2])
        assert np.isnan(out[1, 1])

        with pytest.raises(ValueError, match="String column names require"):
            PhysiologicalZeroReplacer(columns=["Glucose"]).fit(arr)

        with pytest.raises(ValueError, match="out of bounds"):
            PhysiologicalZeroReplacer(columns=[5]).fit(arr)

        with pytest.raises(ValueError, match="Expected 2D"):
            PhysiologicalZeroReplacer(columns=[0]).fit(np.array([1.0, 2.0]))


class TestValidationAndEdgeCases:
    def test_unfitted_errors(self, tmp_path):
        runner = DiabetesModelPipeline()
        X, _ = _make_synthetic_dataset(n_per_class=3)

        with pytest.raises(NotFittedError):
            runner.predict_proba(X)
        with pytest.raises(NotFittedError):
            runner.predict(X)
        with pytest.raises(NotFittedError):
            runner.save_model(tmp_path / "model.joblib")

    @pytest.mark.parametrize("bad_threshold", [-0.1, 1.1, np.nan, np.inf, True, "0.5"])
    def test_invalid_threshold_rejected(self, bad_threshold):
        with pytest.raises(ValueError, match="threshold"):
            DiabetesModelPipeline(threshold=bad_threshold)

        X, y = _make_synthetic_dataset(n_per_class=6)
        runner = DiabetesModelPipeline().fit(X, y)
        with pytest.raises(ValueError, match="threshold"):
            runner.predict(X, threshold=bad_threshold)

    def test_inference_zero_and_nan_equivalence(self):
        X, y = _make_synthetic_dataset(n_per_class=12)
        runner = DiabetesModelPipeline(random_state=42).fit(X, y)

        sample_with_zeros = X.iloc[[0, 1]].copy()
        sample_with_zeros.loc[sample_with_zeros.index[0], ["Glucose", "Insulin", "BMI"]] = 0.0
        sample_with_zeros.loc[sample_with_zeros.index[1], ["BloodPressure", "SkinThickness"]] = 0

        sample_with_nans = sample_with_zeros.copy()
        for col in DiabetesModelPipeline.PHYSIOLOGICAL_ZERO_COLUMNS:
            sample_with_nans[col] = sample_with_nans[col].replace(0, np.nan)

        probs_zeros = runner.predict_proba(sample_with_zeros)
        probs_nans = runner.predict_proba(sample_with_nans)
        np.testing.assert_allclose(probs_zeros, probs_nans)

    def test_input_formats_and_column_order_invariance(self):
        X, y = _make_synthetic_dataset(n_per_class=10)
        runner = DiabetesModelPipeline(random_state=42).fit(X, y)

        row = X.iloc[0]
        p_df = runner.predict_proba(X.iloc[[0]])
        p_reordered = runner.predict_proba(X.iloc[[0]][list(reversed(X.columns))])
        p_dict = runner.predict_proba(row.to_dict())
        p_list_dicts = runner.predict_proba([row.to_dict()])
        p_ndarray = runner.predict_proba(X.iloc[[0]].to_numpy())

        np.testing.assert_allclose(p_df, p_reordered)
        np.testing.assert_allclose(p_df, p_dict)
        np.testing.assert_allclose(p_df, p_list_dicts)
        np.testing.assert_allclose(p_df, p_ndarray)

    def test_schema_and_domain_validation_errors(self):
        X, y = _make_synthetic_dataset(n_per_class=8)
        runner = DiabetesModelPipeline().fit(X, y)

        with pytest.raises(ValueError, match="Missing required feature"):
            runner.predict(X.drop(columns=["Glucose"]))

        with pytest.raises(ValueError, match="Outcome"):
            bad_df = X.copy()
            bad_df["Outcome"] = y
            runner.predict(bad_df)

        with pytest.raises(ValueError, match="empty"):
            runner.predict(X.iloc[0:0])

        with pytest.raises(ValueError, match="Expected 2D"):
            runner.predict(np.ones(8))

        with pytest.raises(ValueError, match="Expected 8 feature columns"):
            runner.predict(np.ones((2, 7)))

        with pytest.raises(ValueError, match="non-numeric"):
            bad_str = X.iloc[[0]].copy()
            bad_str["Glucose"] = "high"
            runner.predict(bad_str)

        with pytest.raises(ValueError, match="boolean"):
            bad_bool = X.iloc[[0]].copy()
            bad_bool["Pregnancies"] = True
            runner.predict(bad_bool)

        with pytest.raises(ValueError, match="inf"):
            bad_inf = X.iloc[[0]].copy()
            bad_inf["BMI"] = np.inf
            runner.predict(bad_inf)

        with pytest.raises(ValueError, match="negative"):
            bad_neg = X.iloc[[0]].copy()
            bad_neg["Insulin"] = -5.0
            runner.predict(bad_neg)

        with pytest.raises(ValueError, match="strictly positive"):
            bad_age = X.iloc[[0]].copy()
            bad_age["Age"] = 0
            runner.predict(bad_age)

        with pytest.raises(ValueError, match="strictly positive"):
            bad_dpf = X.iloc[[0]].copy()
            bad_dpf["DiabetesPedigreeFunction"] = 0.0
            runner.predict(bad_dpf)

    def test_target_validation_errors(self):
        X, y = _make_synthetic_dataset(n_per_class=6)
        runner = DiabetesModelPipeline()

        with pytest.raises(ValueError, match="Provide both X and y"):
            runner.fit(X=X)

        with pytest.raises(ValueError, match="do not match"):
            runner.fit(X, y.iloc[:-1])

        with pytest.raises(ValueError, match="NaN or \\+/-inf"):
            bad_y = y.astype(float).copy()
            bad_y.iloc[0] = np.nan
            runner.fit(X, bad_y)

        with pytest.raises(ValueError, match="binary values 0 and 1"):
            bad_y = y.copy()
            bad_y.iloc[0] = 2
            runner.fit(X, bad_y)

        with pytest.raises(ValueError, match="both positive"):
            runner.fit(X, pd.Series([0] * len(X)))

    def test_all_zero_training_column_rejected(self):
        X, y = _make_synthetic_dataset(n_per_class=6)
        X["Insulin"] = 0.0
        runner = DiabetesModelPipeline()
        with pytest.raises(ValueError, match="no valid non-missing values"):
            runner.fit(X, y)

    def test_cv_does_not_clobber_fitted_state_and_validates_splits(self):
        X, y = _make_synthetic_dataset(n_per_class=8)
        runner = DiabetesModelPipeline(random_state=42).fit(X, y)

        preds_before = runner.predict(X)
        metrics = runner.evaluate_cv(n_splits=4, X=X, y=y)
        preds_after = runner.predict(X)

        assert runner.is_fitted_ is True
        np.testing.assert_array_equal(preds_before, preds_after)
        assert set(metrics.keys()) == {
            "mean_accuracy",
            "mean_precision",
            "mean_recall",
            "mean_f1",
            "mean_roc_auc",
        }
        assert all(0.0 <= v <= 1.0 and np.isfinite(v) for v in metrics.values())

        with pytest.raises(ValueError, match="n_splits"):
            runner.evaluate_cv(n_splits=1, X=X, y=y)
        with pytest.raises(ValueError, match="n_splits"):
            runner.evaluate_cv(n_splits=True, X=X, y=y)
        with pytest.raises(ValueError, match="smallest class count"):
            runner.evaluate_cv(n_splits=9, X=X, y=y)

    def test_threshold_predictions_and_determinism(self):
        X, y = _make_synthetic_dataset(n_per_class=12)
        r1 = DiabetesModelPipeline(random_state=123).fit(X, y)
        r2 = DiabetesModelPipeline(random_state=123).fit(X, y)

        np.testing.assert_allclose(r1.predict_proba(X), r2.predict_proba(X))
        assert r1.evaluate_cv(n_splits=3, X=X, y=y) == r2.evaluate_cv(
            n_splits=3, X=X, y=y
        )

        probs = r1.predict_proba(X)[:, 1]
        assert np.all(r1.predict(X, threshold=0.0) == 1)
        np.testing.assert_array_equal(
            r1.predict(X, threshold=1.0), (probs >= 1.0).astype(int)
        )
        np.testing.assert_array_equal(
            r1.predict(X, threshold=0.6), (probs >= 0.6).astype(int)
        )
        assert r1.predict(X, threshold=0.2).sum() >= r1.predict(X, threshold=0.8).sum()

    def test_no_test_batch_leakage_during_inference(self):
        X, y = _make_synthetic_dataset(n_per_class=12)
        runner = DiabetesModelPipeline(random_state=42).fit(X, y)

        probe = X.iloc[[0]].copy()
        probe.loc[probe.index[0], ["Glucose", "Insulin"]] = 0.0

        outlier = X.iloc[[1]].copy()
        outlier.loc[outlier.index[0], ["Glucose", "Insulin", "BMI"]] = 999.0

        prob_single = runner.predict_proba(probe)
        prob_with_outlier = runner.predict_proba(pd.concat([probe, outlier], ignore_index=True))
        np.testing.assert_allclose(prob_single, prob_with_outlier[[0]])

    def test_model_persistence_roundtrip(self, tmp_path):
        X, y = _make_synthetic_dataset(n_per_class=10)
        runner = DiabetesModelPipeline(random_state=42, threshold=0.45).fit(X, y)

        model_file = tmp_path / "artifacts" / "diabetes_model.joblib"
        saved_path = runner.save_model(model_file)
        assert saved_path.is_file()

        loaded = DiabetesModelPipeline.load_model(saved_path)
        assert loaded.is_fitted_ is True
        assert loaded.threshold == 0.45
        assert loaded.random_state == 42

        probe = X.iloc[[0, 5, 12]].copy()
        probe.loc[probe.index[0], "Glucose"] = 0.0
        np.testing.assert_allclose(
            runner.predict_proba(probe), loaded.predict_proba(probe)
        )
        np.testing.assert_array_equal(runner.predict(probe), loaded.predict(probe))

        with pytest.raises(FileNotFoundError):
            DiabetesModelPipeline.load_model(tmp_path / "missing.joblib")

        bad_artifact = tmp_path / "bad.joblib"
        joblib.dump({"unexpected": 1}, bad_artifact)
        with pytest.raises(ValueError, match="Invalid model artifact"):
            DiabetesModelPipeline.load_model(bad_artifact)

    def test_missing_or_invalid_csv_path(self, tmp_path):
        missing = tmp_path / "does_not_exist.csv"
        with pytest.raises(FileNotFoundError):
            DiabetesModelPipeline(data_path=missing).load_and_clean_data()

        empty_csv = tmp_path / "empty.csv"
        empty_csv.write_text("Pregnancies,Glucose,Outcome\n")
        with pytest.raises(ValueError, match="empty"):
            DiabetesModelPipeline(data_path=empty_csv).load_and_clean_data()

        no_target = tmp_path / "no_target.csv"
        X, _ = _make_synthetic_dataset(n_per_class=2)
        X.to_csv(no_target, index=False)
        with pytest.raises(ValueError, match="Outcome"):
            DiabetesModelPipeline(data_path=no_target).load_and_clean_data()


class TestDatasetIntegration:
    def test_load_and_clean_real_dataset(self):
        runner = DiabetesModelPipeline(data_path=DATA_PATH)
        X, y = runner.load_and_clean_data()

        assert X.shape == (768, 8)
        assert y.shape == (768,)
        assert list(X.columns) == list(DiabetesModelPipeline.FEATURE_COLUMNS)
        assert (X["Pregnancies"] == 0).sum() == 111
        for col in DiabetesModelPipeline.PHYSIOLOGICAL_ZERO_COLUMNS:
            assert (X[col] == 0).sum() == 0
            assert X[col].isna().sum() > 0

    def test_real_dataset_cv_and_fit_predict(self):
        runner = DiabetesModelPipeline(data_path=DATA_PATH, random_state=42)
        metrics = runner.evaluate_cv(n_splits=5)

        assert metrics["mean_roc_auc"] > 0.75
        assert metrics["mean_accuracy"] > 0.70

        runner.fit()
        X_raw = pd.read_csv(DATA_PATH).drop(columns=["Outcome"])
        probs = runner.predict_proba(X_raw)
        preds = runner.predict(X_raw)

        assert probs.shape == (768, 2)
        np.testing.assert_allclose(probs.sum(axis=1), 1.0)
        assert preds.shape == (768,)
        assert set(np.unique(preds)).issubset({0, 1})
