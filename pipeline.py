import numpy as np
import pandas as pd
from typing import Dict, Any, Tuple
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, roc_auc_score


class DiabetesModelPipeline:
    """
    Production-grade preprocessing and cross-validation pipeline for 
    diabetes onset prediction on Pima Indians Diabetes Dataset.
    
    Handles biological zero-value imputation (e.g. Glucose, BloodPressure, Insulin cannot biologically be 0),
    feature scaling, and stratified ensemble cross-validation.
    """

    PHYSIOLOGICAL_ZERO_COLUMNS = [
        'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI'
    ]

    def __init__(self, data_path: str = "Diabetes Prediction/diabetes.csv"):
        self.data_path = data_path
        self.df: pd.DataFrame = None
        self.pipeline: Pipeline = None

    def load_and_clean_data(self) -> Tuple[pd.DataFrame, pd.Series]:
        """Loads data and converts invalid physiological zero entries into NaN for imputation."""
        self.df = pd.read_csv(self.data_path)
        
        X = self.df.drop(columns=['Outcome']).copy()
        y = self.df['Outcome'].copy()

        # Replace 0 with NaN for features where 0 represents missing measurement
        for col in self.PHYSIOLOGICAL_ZERO_COLUMNS:
            if col in X.columns:
                X[col] = X[col].replace(0, np.nan)

        return X, y

    def build_pipeline(self) -> Pipeline:
        """Constructs an end-to-end scikit-learn Pipeline with Median Imputation and Random Forest."""
        self.pipeline = Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler()),
            ('classifier', RandomForestClassifier(
                n_estimators=150,
                max_depth=6,
                min_samples_split=4,
                random_state=42,
                class_weight='balanced'
            ))
        ])
        return self.pipeline

    def evaluate_cv(self, n_splits: int = 5) -> Dict[str, float]:
        """Runs Stratified 5-Fold Cross Validation and computes robust generalization metrics."""
        X, y = self.load_and_clean_data()
        pipeline = self.build_pipeline()

        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        scoring = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']

        cv_results = cross_validate(pipeline, X, y, cv=cv, scoring=scoring, return_train_score=False)

        metrics = {
            "mean_accuracy": round(float(np.mean(cv_results['test_accuracy'])), 4),
            "mean_precision": round(float(np.mean(cv_results['test_precision'])), 4),
            "mean_recall": round(float(np.mean(cv_results['test_recall'])), 4),
            "mean_f1": round(float(np.mean(cv_results['test_f1'])), 4),
            "mean_roc_auc": round(float(np.mean(cv_results['test_roc_auc'])), 4),
        }
        return metrics


if __name__ == "__main__":
    runner = DiabetesModelPipeline()
    results = runner.evaluate_cv()
    print("Cross-Validation Generalization Performance:")
    for k, v in results.items():
        print(f"  {k}: {v}")
