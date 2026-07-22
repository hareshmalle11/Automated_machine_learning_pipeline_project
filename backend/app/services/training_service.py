import os
import time
import pickle
import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional, Tuple
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from backend.app.core.config import settings
from backend.app.ml.algorithms.algorithms import ModelRegistry
from backend.app.ml.evaluation.evaluation import MLEvaluator
from backend.app.ml.tuning.tuning import MLTuner
from backend.app.utils import save_object

class TrainingService:
    @staticmethod
    def _prepare_xy(df: pd.DataFrame, target_col: str, problem_type: str) -> Tuple[pd.DataFrame, pd.Series, Optional[LabelEncoder]]:
        X = df.drop(columns=[target_col])
        y = df[target_col]
        
        # Ensure dummy columns for any remaining categorical features
        X = pd.get_dummies(X, drop_first=False)
        
        label_encoder = None
        if problem_type == "classification" and not np.issubdtype(y.dtype, np.number):
            label_encoder = LabelEncoder()
            y = pd.Series(label_encoder.fit_transform(y.astype(str)), index=y.index)
            
        return X, y, label_encoder

    @staticmethod
    def train_models(
        dataset_path: str,
        problem_type: str,  # regression, classification, clustering
        model_names: List[str],
        target_column: Optional[str] = None,
        test_size: float = 0.2,
        cv_folds: int = 5,
        scoring: Optional[str] = None,
        custom_params: Optional[Dict[str, Dict[str, Any]]] = None,
        run_tuning: bool = False,
        tuning_trials: int = 15
    ) -> Dict[str, Any]:
        """
        Orchestrates model training, evaluation, comparison, and winner selection.
        """
        df = pd.read_csv(dataset_path)
        custom_params = custom_params or {}

        # 1. Prepare Features & Targets
        label_encoder = None
        if problem_type != "clustering":
            if not target_column or target_column not in df.columns:
                raise ValueError("Target column is required for supervised tasks.")
            X, y, label_encoder = TrainingService._prepare_xy(df, target_column, problem_type)
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)
        else:
            X = pd.get_dummies(df, drop_first=False)
            X_train, X_test = train_test_split(X, test_size=test_size, random_state=42)
            y_train = y_test = None

        # Determine registry based on task
        if problem_type == "regression":
            registry = ModelRegistry.get_regression_models()
            primary_metric = "R2"
        elif problem_type == "classification":
            registry = ModelRegistry.get_classification_models()
            primary_metric = "Accuracy"
        else:
            registry = ModelRegistry.get_clustering_models()
            primary_metric = "Silhouette"

        results = []
        trained_models = {}

        # 2. Iterate and train each model
        for name in model_names:
            if name not in registry:
                continue
            
            model_cls = registry[name]
            params = custom_params.get(name, {})
            start_time = time.perf_counter()

            try:
                # 3. Optional Tuning
                if run_tuning:
                    tuning_res = MLTuner.tune_model(
                        model_name=name,
                        problem_type=problem_type,
                        X_train=X_train,
                        X_test=X_test,
                        y_train=y_train,
                        y_test=y_test,
                        n_trials=tuning_trials,
                        scoring=scoring
                    )
                    params.update(tuning_res["best_params"])

                # Instantiate model with parameters
                model_inst = model_cls(**params)
                
                # Fit model
                if problem_type != "clustering":
                    model_inst.fit(X_train, y_train)
                    y_pred = model_inst.predict(X_test)
                    
                    y_prob = None
                    if problem_type == "classification" and hasattr(model_inst, "predict_proba"):
                        y_prob = model_inst.predict_proba(X_test)
                        
                    metrics = MLEvaluator.evaluate_classification(y_test, y_pred, y_prob) if problem_type == "classification" else MLEvaluator.evaluate_regression(y_test, y_pred)
                else:
                    labels = model_inst.fit_predict(X_train)
                    # Unsupervised fit for predictive wrapper (KNeighbors wrapper for clustering prediction)
                    if not hasattr(model_inst, "predict"):
                        from sklearn.neighbors import KNeighborsClassifier
                        knn = KNeighborsClassifier(n_neighbors=1)
                        knn.fit(X_train, labels)
                        model_inst.predict_wrapper = knn
                        
                    # Evaluation
                    metrics = MLEvaluator.evaluate_clustering(X_train.values, labels)

                duration = time.perf_counter() - start_time
                metrics["TrainingTime"] = float(duration)
                metrics["Parameters"] = params

                results.append({
                    "model_name": name,
                    "metrics": metrics,
                    "primary_score": float(metrics[primary_metric])
                })
                trained_models[name] = model_inst

            except Exception as e:
                # Log model failure but keep others running
                results.append({
                    "model_name": name,
                    "metrics": {},
                    "primary_score": -9999.0,
                    "error": str(e)
                })

        # 4. Determine Winner
        valid_results = [r for r in results if r["primary_score"] != -9999.0]
        if not valid_results:
            raise RuntimeError("No models trained successfully.")

        winner = max(valid_results, key=lambda x: x["primary_score"])
        winner_name = winner["model_name"]
        winner_model = trained_models[winner_name]

        # 5. Save best model bundle
        model_filename = f"model_winner_{int(time.time())}.pkl"
        model_filepath = os.path.join(settings.MODEL_DIR, model_filename)
        
        # Collect metadata bundle
        bundle = {
            "model": winner_model,
            "model_name": winner_name,
            "problem_type": problem_type,
            "parameters": winner["metrics"]["Parameters"],
            "metrics": winner["metrics"],
            "feature_columns": X.columns.tolist(),
            "input_columns": df.drop(columns=[target_column]).columns.tolist() if target_column else df.columns.tolist(),
            "target_column": target_column,
            "label_encoder": label_encoder
        }
        
        save_object(model_filepath, bundle)

        return {
            "success": True,
            "winner_name": winner_name,
            "winner_score": winner["primary_score"],
            "model_filepath": model_filepath,
            "model_filename": model_filename,
            "results": results
        }
