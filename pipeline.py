from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple, Union

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import NotFittedError
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted


class PhysiologicalZeroReplacer(BaseEstimator, TransformerMixin):
    """
    Scikit-learn transformer that converts biologically impossible zero
    measurements into NaN within the pipeline so imputation state stays
    strictly isolated across CV folds and inference calls.
    """

    def __init__(self, columns: Optional[Sequence[Union[str, int]]] = None):
        self.columns = columns

    def fit(self, X: Any, y: Any = None) -> "PhysiologicalZeroReplacer":
        if isinstance(X, pd.DataFrame):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
            self.n_features_in_ = X.shape[1]
            target_cols = set(self.columns) if self.columns is not None else set()
            self.column_indices_ = [
                idx for idx, col in enumerate(X.columns) if col in target_cols
            ]
        else:
            arr = np.asarray(X)
            if arr.ndim != 2:
                raise ValueError(f"Expected 2D input array, got shape {arr.shape}.")
            self.n_features_in_ = arr.shape[1]
            if self.columns is None:
                self.column_indices_ = []
            elif all(
                isinstance(col, (int, np.integer)) and not isinstance(col, bool)
                for col in self.columns
            ):
                indices = [int(col) for col in self.columns]
                if any(idx < 0 or idx >= self.n_features_in_ for idx in indices):
                    raise ValueError(
                        f"Column indices {indices} out of bounds for {self.n_features_in_} features."
                    )
                self.column_indices_ = indices
            else:
                raise ValueError(
                    "String column names require a pandas DataFrame input; "
                    "pass integer column indices for NumPy array inputs."
                )
        return self

    def transform(self, X: Any) -> Any:
        check_is_fitted(self, "n_features_in_")

        if isinstance(X, pd.DataFrame):
            if hasattr(self, "feature_names_in_"):
                expected = list(self.feature_names_in_)
                missing = [col for col in expected if col not in X.columns]
                if missing:
                    raise ValueError(f"Missing expected feature column(s): {missing}")
                out = X[expected].copy()
            else:
                if X.shape[1] != self.n_features_in_:
                    raise ValueError(
                        f"X has {X.shape[1]} features, expected {self.n_features_in_}."
                    )
                out = X.copy()

            target_cols = (
                [col for col in self.columns if col in out.columns]
                if self.columns is not None
                else []
            )
            for col in target_cols:
                numeric_col = pd.to_numeric(out[col], errors="raise").astype(float)
                out[col] = numeric_col.mask(numeric_col == 0.0, np.nan)
            return out

        arr = np.asarray(X, dtype=float).copy()
        if arr.ndim != 2 or arr.shape[1] != self.n_features_in_:
            raise ValueError(
                f"Expected 2D array with {self.n_features_in_} features, got shape {arr.shape}."
            )
        if self.column_indices_:
            subset = arr[:, self.column_indices_]
            subset[subset == 0.0] = np.nan
            arr[:, self.column_indices_] = subset
        return arr


class DiabetesModelPipeline:
    """
    Production-grade preprocessing and cross-validation pipeline for
    diabetes onset prediction on Pima Indians Diabetes Dataset.

    Handles biological zero-value imputation (e.g. Glucose, BloodPressure, Insulin cannot biologically be 0),
    feature scaling, and stratified ensemble cross-validation.
    """

    FEATURE_COLUMNS = (
        "Pregnancies",
        "Glucose",
        "BloodPressure",
        "SkinThickness",
        "Insulin",
        "BMI",
        "DiabetesPedigreeFunction",
        "Age",
    )
    TARGET_COLUMN = "Outcome"
    PHYSIOLOGICAL_ZERO_COLUMNS = [
        "Glucose",
        "BloodPressure",
        "SkinThickness",
        "Insulin",
        "BMI",
    ]
    STRICTLY_POSITIVE_COLUMNS = ("DiabetesPedigreeFunction", "Age")

    def __init__(
        self,
        data_path: Union[str, Path] = "Diabetes Prediction/diabetes.csv",
        random_state: int = 42,
        threshold: float = 0.5,
        n_estimators: int = 150,
        max_depth: Optional[int] = 6,
        min_samples_split: int = 4,
    ):
        self._validate_threshold(threshold)
        self.data_path = str(data_path)
        self.random_state = int(random_state)
        self.threshold = float(threshold)
        self.n_estimators = int(n_estimators)
        self.max_depth = max_depth
        self.min_samples_split = int(min_samples_split)
        self.df: Optional[pd.DataFrame] = None
        self.pipeline: Optional[Pipeline] = None
        self.is_fitted_: bool = False

    @staticmethod
    def _validate_threshold(threshold: float) -> float:
        if (
            isinstance(threshold, bool)
            or not isinstance(threshold, (int, float, np.integer, np.floating))
            or not np.isfinite(threshold)
            or not (0.0 <= float(threshold) <= 1.0)
        ):
            raise ValueError(
                f"threshold must be a finite number in [0.0, 1.0], got {threshold!r}."
            )
        return float(threshold)

    def _coerce_and_validate_features(self, X: Any) -> pd.DataFrame:
        """Validate schema, numeric types, finiteness, and biological domain bounds."""
        if X is None:
            raise ValueError("Input features cannot be None.")

        if isinstance(X, Mapping):
            df = pd.DataFrame([dict(X)])
        elif isinstance(X, pd.DataFrame):
            df = X.copy()
        elif isinstance(X, (list, tuple)) and len(X) > 0 and isinstance(X[0], Mapping):
            df = pd.DataFrame([dict(row) for row in X])
        else:
            arr = np.asarray(X)
            if arr.ndim != 2:
                raise ValueError(
                    f"Expected 2D input with {len(self.FEATURE_COLUMNS)} features, got shape {arr.shape}."
                )
            if arr.shape[1] != len(self.FEATURE_COLUMNS):
                raise ValueError(
                    f"Expected {len(self.FEATURE_COLUMNS)} feature columns "
                    f"{list(self.FEATURE_COLUMNS)}, got {arr.shape[1]}."
                )
            df = pd.DataFrame(arr, columns=list(self.FEATURE_COLUMNS))

        if len(df) == 0:
            raise ValueError("Input features cannot be empty.")

        if self.TARGET_COLUMN in df.columns:
            raise ValueError(
                f"Input features must not contain target column '{self.TARGET_COLUMN}'."
            )

        missing_cols = [col for col in self.FEATURE_COLUMNS if col not in df.columns]
        if missing_cols:
            raise ValueError(f"Missing required feature column(s): {missing_cols}")

        df = df[list(self.FEATURE_COLUMNS)].copy()

        for col in self.FEATURE_COLUMNS:
            if pd.api.types.is_bool_dtype(df[col]):
                raise ValueError(f"Feature column '{col}' must be numeric, not boolean.")
            try:
                df[col] = pd.to_numeric(df[col], errors="raise").astype(float)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Feature column '{col}' contains non-numeric values."
                ) from exc

        if np.isinf(df.to_numpy(dtype=float)).any():
            inf_cols = [
                col for col in self.FEATURE_COLUMNS if np.isinf(df[col]).any()
            ]
            raise ValueError(f"Input features contain +/-inf in column(s): {inf_cols}")

        neg_cols = [col for col in self.FEATURE_COLUMNS if (df[col] < 0).any()]
        if neg_cols:
            raise ValueError(
                f"Input features cannot be negative in column(s): {neg_cols}"
            )

        non_pos_cols = [
            col for col in self.STRICTLY_POSITIVE_COLUMNS if (df[col] <= 0).any()
        ]
        if non_pos_cols:
            raise ValueError(
                f"Input features must be strictly positive (> 0) in column(s): {non_pos_cols}"
            )

        return df

    def _validate_target(self, y: Any, expected_len: int) -> pd.Series:
        """Validate binary target labels (0/1) with no missing or non-finite values."""
        if y is None:
            raise ValueError("Target 'Outcome' cannot be None.")

        if isinstance(y, pd.DataFrame):
            if y.shape[1] != 1:
                raise ValueError(f"Expected 1D target, got DataFrame with shape {y.shape}.")
            series = y.iloc[:, 0].copy()
        elif isinstance(y, pd.Series):
            series = y.copy()
        else:
            arr = np.asarray(y)
            if arr.ndim != 1:
                raise ValueError(f"Expected 1D target array, got shape {arr.shape}.")
            series = pd.Series(arr, name=self.TARGET_COLUMN)

        if len(series) != expected_len:
            raise ValueError(
                f"Feature and target lengths do not match: {expected_len} != {len(series)}."
            )

        if pd.api.types.is_bool_dtype(series):
            raise ValueError("Target 'Outcome' must contain integer 0/1 labels, not booleans.")

        try:
            numeric = pd.to_numeric(series, errors="raise").astype(float)
        except (TypeError, ValueError) as exc:
            raise ValueError("Target 'Outcome' contains non-numeric values.") from exc

        if numeric.isna().any() or np.isinf(numeric.to_numpy(dtype=float)).any():
            raise ValueError("Target 'Outcome' cannot contain NaN or +/-inf values.")

        if not np.all(np.isin(numeric.to_numpy(), [0.0, 1.0])):
            raise ValueError("Target 'Outcome' must contain only binary values 0 and 1.")

        target = numeric.astype(int).reset_index(drop=True)
        if target.nunique() < 2:
            raise ValueError(
                "Target 'Outcome' must contain both positive (1) and negative (0) classes."
            )
        return target

    def _load_validated_raw_data(self) -> Tuple[pd.DataFrame, pd.Series]:
        """Load dataset from CSV and validate schema, features, and target without mutating zeros."""
        path = Path(self.data_path)
        if not path.is_file():
            raise FileNotFoundError(f"Dataset file not found: {path}")

        df = pd.read_csv(path)
        if df.empty:
            raise ValueError(f"Dataset file is empty: {path}")
        if self.TARGET_COLUMN not in df.columns:
            raise ValueError(
                f"Dataset is missing required target column '{self.TARGET_COLUMN}'."
            )

        self.df = df
        X = self._coerce_and_validate_features(df.drop(columns=[self.TARGET_COLUMN]))
        y = self._validate_target(df[self.TARGET_COLUMN], expected_len=len(X))
        return X.reset_index(drop=True), y

    def _validate_non_empty_training_columns(self, X: pd.DataFrame) -> None:
        """Ensure every feature column retains at least one observed value after zero->NaN."""
        replacer = PhysiologicalZeroReplacer(columns=list(self.PHYSIOLOGICAL_ZERO_COLUMNS))
        transformed = replacer.fit_transform(X)
        all_missing = [
            col for col in self.FEATURE_COLUMNS if transformed[col].isna().all()
        ]
        if all_missing:
            raise ValueError(
                f"Training feature column(s) {all_missing} have no valid non-missing "
                "values after physiological zero replacement."
            )

    def load_and_clean_data(self) -> Tuple[pd.DataFrame, pd.Series]:
        """Loads data and converts invalid physiological zero entries into NaN for imputation."""
        X_raw, y = self._load_validated_raw_data()
        replacer = PhysiologicalZeroReplacer(columns=list(self.PHYSIOLOGICAL_ZERO_COLUMNS))
        X_clean = replacer.fit_transform(X_raw)
        return X_clean, y

    def _create_pipeline(self) -> Pipeline:
        """Construct an unfitted end-to-end scikit-learn Pipeline."""
        return Pipeline(
            [
                (
                    "zero_imputer",
                    PhysiologicalZeroReplacer(
                        columns=list(self.PHYSIOLOGICAL_ZERO_COLUMNS)
                    ),
                ),
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=self.n_estimators,
                        max_depth=self.max_depth,
                        min_samples_split=self.min_samples_split,
                        random_state=self.random_state,
                        class_weight="balanced",
                    ),
                ),
            ]
        )

    def build_pipeline(self) -> Pipeline:
        """Constructs an end-to-end scikit-learn Pipeline with Median Imputation and Random Forest."""
        self.pipeline = self._create_pipeline()
        self.is_fitted_ = False
        return self.pipeline

    def fit(
        self,
        X: Optional[Any] = None,
        y: Optional[Any] = None,
    ) -> "DiabetesModelPipeline":
        """Fit the end-to-end preprocessing and classification pipeline."""
        if (X is None) != (y is None):
            raise ValueError("Provide both X and y, or omit both to load from data_path.")

        if X is None and y is None:
            X_df, y_series = self._load_validated_raw_data()
        else:
            X_df = self._coerce_and_validate_features(X).reset_index(drop=True)
            y_series = self._validate_target(y, expected_len=len(X_df))

        self._validate_non_empty_training_columns(X_df)

        pipeline = self._create_pipeline()
        pipeline.fit(X_df, y_series)
        self.pipeline = pipeline
        self.is_fitted_ = True
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        """Predict class probabilities [P(Outcome=0), P(Outcome=1)] for raw or cleaned inputs."""
        if not self.is_fitted_ or self.pipeline is None:
            raise NotFittedError(
                "This DiabetesModelPipeline instance is not fitted yet. Call 'fit' first."
            )
        X_df = self._coerce_and_validate_features(X)
        return self.pipeline.predict_proba(X_df)

    def predict(
        self,
        X: Any,
        threshold: Optional[float] = None,
    ) -> np.ndarray:
        """Predict binary diabetes onset labels using the configured or provided threshold."""
        effective_threshold = (
            self.threshold if threshold is None else self._validate_threshold(threshold)
        )
        positive_probs = self.predict_proba(X)[:, 1]
        return (positive_probs >= effective_threshold).astype(int)

    def evaluate_cv(
        self,
        n_splits: int = 5,
        X: Optional[Any] = None,
        y: Optional[Any] = None,
    ) -> Dict[str, float]:
        """Runs Stratified 5-Fold Cross Validation and computes robust generalization metrics."""
        if (
            isinstance(n_splits, bool)
            or not isinstance(n_splits, (int, np.integer))
            or int(n_splits) < 2
        ):
            raise ValueError(f"n_splits must be an integer >= 2, got {n_splits!r}.")
        n_splits = int(n_splits)

        if (X is None) != (y is None):
            raise ValueError("Provide both X and y, or omit both to load from data_path.")

        if X is None and y is None:
            X_df, y_series = self._load_validated_raw_data()
        else:
            X_df = self._coerce_and_validate_features(X).reset_index(drop=True)
            y_series = self._validate_target(y, expected_len=len(X_df))

        min_class_count = int(y_series.value_counts().min())
        if n_splits > min_class_count:
            raise ValueError(
                f"n_splits={n_splits} cannot exceed smallest class count ({min_class_count})."
            )

        base_pipeline = self._create_pipeline()
        cv = StratifiedKFold(
            n_splits=n_splits, shuffle=True, random_state=self.random_state
        )

        accuracies, precisions, recalls, f1s, roc_aucs = [], [], [], [], []
        for train_idx, val_idx in cv.split(X_df, y_series):
            X_train, y_train = X_df.iloc[train_idx], y_series.iloc[train_idx]
            X_val, y_val = X_df.iloc[val_idx], y_series.iloc[val_idx]

            self._validate_non_empty_training_columns(X_train)

            fold_pipeline = clone(base_pipeline)
            fold_pipeline.fit(X_train, y_train)
            y_prob = fold_pipeline.predict_proba(X_val)[:, 1]
            y_pred = (y_prob >= self.threshold).astype(int)

            accuracies.append(accuracy_score(y_val, y_pred))
            precisions.append(precision_score(y_val, y_pred, zero_division=0))
            recalls.append(recall_score(y_val, y_pred, zero_division=0))
            f1s.append(f1_score(y_val, y_pred, zero_division=0))
            roc_aucs.append(roc_auc_score(y_val, y_prob))

        return {
            "mean_accuracy": round(float(np.mean(accuracies)), 4),
            "mean_precision": round(float(np.mean(precisions)), 4),
            "mean_recall": round(float(np.mean(recalls)), 4),
            "mean_f1": round(float(np.mean(f1s)), 4),
            "mean_roc_auc": round(float(np.mean(roc_aucs)), 4),
        }

    def save_model(self, path: Union[str, Path]) -> Path:
        """Persist a fitted pipeline and configuration metadata to disk via joblib."""
        if not self.is_fitted_ or self.pipeline is None:
            raise NotFittedError(
                "Cannot save an unfitted DiabetesModelPipeline. Call 'fit' first."
            )
        target_path = Path(path)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "pipeline": self.pipeline,
            "feature_columns": list(self.FEATURE_COLUMNS),
            "physiological_zero_columns": list(self.PHYSIOLOGICAL_ZERO_COLUMNS),
            "data_path": self.data_path,
            "random_state": self.random_state,
            "threshold": self.threshold,
            "n_estimators": self.n_estimators,
            "max_depth": self.max_depth,
            "min_samples_split": self.min_samples_split,
        }
        joblib.dump(payload, target_path)
        return target_path

    @classmethod
    def load_model(cls, path: Union[str, Path]) -> "DiabetesModelPipeline":
        """Load a persisted DiabetesModelPipeline artifact from disk."""
        source_path = Path(path)
        if not source_path.is_file():
            raise FileNotFoundError(f"Model artifact not found: {source_path}")

        payload = joblib.load(source_path)
        required_keys = {"pipeline", "random_state", "threshold"}
        if not isinstance(payload, dict) or not required_keys.issubset(payload.keys()):
            raise ValueError(f"Invalid model artifact structure in {source_path}.")

        instance = cls(
            data_path=payload.get("data_path", "Diabetes Prediction/diabetes.csv"),
            random_state=payload["random_state"],
            threshold=payload["threshold"],
            n_estimators=payload.get("n_estimators", 150),
            max_depth=payload.get("max_depth", 6),
            min_samples_split=payload.get("min_samples_split", 4),
        )
        pipeline = payload["pipeline"]
        check_is_fitted(pipeline)
        instance.pipeline = pipeline
        instance.is_fitted_ = True
        return instance


if __name__ == "__main__":
    runner = DiabetesModelPipeline()
    results = runner.evaluate_cv()
    print("Cross-Validation Generalization Performance:")
    for k, v in results.items():
        print(f"  {k}: {v}")
