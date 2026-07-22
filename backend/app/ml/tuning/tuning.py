import optuna
import numpy as np
import pandas as pd
from typing import Dict, Any, Type, Optional
from sklearn.base import BaseEstimator
from sklearn.metrics import accuracy_score, r2_score, f1_score, silhouette_score
from sklearn.neighbors import KNeighborsClassifier
from backend.app.ml.algorithms.algorithms import ModelRegistry

# Shut down verbose optuna logs
optuna.logging.set_verbosity(optuna.logging.WARNING)

class MLTuner:
    @staticmethod
    def get_optuna_params(trial: optuna.Trial, model_name: str) -> Dict[str, Any]:
        """
        Dynamically define search spaces for model parameters.
        """
        if "RandomForest" in model_name:
            return {
                "n_estimators": trial.suggest_int("n_estimators", 50, 400, step=50),
                "max_depth": trial.suggest_int("max_depth", 3, 20),
                "min_samples_split": trial.suggest_int("min_samples_split", 2, 10),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10)
            }
        elif "XGB" in model_name:
            return {
                "n_estimators": trial.suggest_int("n_estimators", 50, 400, step=50),
                "max_depth": trial.suggest_int("max_depth", 3, 10),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0)
            }
        elif "LGBM" in model_name:
            return {
                "n_estimators": trial.suggest_int("n_estimators", 50, 400, step=50),
                "max_depth": trial.suggest_int("max_depth", -1, 15),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
                "num_leaves": trial.suggest_int("num_leaves", 15, 63)
            }
        elif "CatBoost" in model_name:
            return {
                "iterations": trial.suggest_int("iterations", 50, 300, step=50),
                "depth": trial.suggest_int("depth", 4, 10),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
                "verbose": 0
            }
        elif "SVR" == model_name or "SVC" == model_name:
            return {
                "C": trial.suggest_float("C", 0.1, 10.0, log=True),
                "kernel": trial.suggest_categorical("kernel", ["linear", "rbf", "poly"]),
                "gamma": trial.suggest_categorical("gamma", ["scale", "auto"])
            }
        elif "LogisticRegression" == model_name or "Ridge" == model_name or "Lasso" == model_name:
            # Shared solver space or penalty space
            alpha_or_c = trial.suggest_float("C" if model_name == "LogisticRegression" else "alpha", 0.01, 10.0, log=True)
            params = {}
            if model_name == "LogisticRegression":
                params["C"] = alpha_or_c
                params["max_iter"] = 1000
            else:
                params["alpha"] = alpha_or_c
            return params
        elif "KNeighbors" in model_name:
            return {
                "n_neighbors": trial.suggest_int("n_neighbors", 2, 15),
                "weights": trial.suggest_categorical("weights", ["uniform", "distance"]),
                "metric": trial.suggest_categorical("metric", ["euclidean", "manhattan"])
            }
        elif "DecisionTree" in model_name:
            return {
                "max_depth": trial.suggest_int("max_depth", 2, 20),
                "min_samples_split": trial.suggest_int("min_samples_split", 2, 10)
            }
        elif "KMeans" == model_name:
            return {
                "n_clusters": trial.suggest_int("n_clusters", 2, 8),
                "init": trial.suggest_categorical("init", ["k-means++", "random"]),
                "n_init": 10,
                "random_state": 42
            }
        elif "DBSCAN" == model_name:
            return {
                "eps": trial.suggest_float("eps", 0.1, 2.0),
                "min_samples": trial.suggest_int("min_samples", 2, 10)
            }
        return {}

    @staticmethod
    def tune_model(
        model_name: str,
        problem_type: str,
        X_train: pd.DataFrame,
        X_test: pd.DataFrame,
        y_train: Optional[pd.Series] = None,
        y_test: Optional[pd.Series] = None,
        n_trials: int = 15,
        scoring: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Run Optuna search for a specific model class and return best trial settings.
        """
        problem_type = problem_type.lower()
        
        # Load registry models
        if problem_type == "regression":
            registry = ModelRegistry.get_regression_models()
        elif problem_type == "classification":
            registry = ModelRegistry.get_classification_models()
        else:
            registry = ModelRegistry.get_clustering_models()

        if model_name not in registry:
            raise ValueError(f"Model {model_name} is not registered.")

        model_cls = registry[model_name]

        # Define objective function for optuna
        def objective(trial: optuna.Trial) -> float:
            params = MLTuner.get_optuna_params(trial, model_name)
            model_inst = model_cls(**params)

            if problem_type == "supervised" or problem_type in ["regression", "classification"]:
                model_inst.fit(X_train, y_train)
                preds = model_inst.predict(X_test)
                
                if problem_type == "regression":
                    # Maximize R2
                    return float(r2_score(y_test, preds))
                else:
                    # Maximize F1 or Accuracy
                    if scoring == "f1":
                        classes = np.unique(y_train)
                        is_binary = len(classes) == 2
                        avg_method = "binary" if is_binary else "weighted"
                        return float(f1_score(y_test, preds, average=avg_method, zero_division=0))
                    return float(accuracy_score(y_test, preds))
            else:
                # Unsupervised clustering
                labels = model_inst.fit_predict(X_train)
                # Silhouette score (Maximize)
                if len(set(labels)) > 1:
                    score = float(silhouette_score(X_train, labels))
                else:
                    score = -1.0
                return score

        study = optuna.create_study(direction="maximize")
        study.optimize(objective, n_trials=n_trials)

        trial_logs = []
        for t in study.trials:
            if t.state == optuna.trial.TrialState.COMPLETE:
                trial_logs.append({
                    "trial_number": t.number,
                    "value": float(t.value) if t.value is not None else 0.0,
                    "params": t.params
                })

        return {
            "model_name": model_name,
            "best_params": study.best_params,
            "best_value": float(study.best_value),
            "trial_logs": trial_logs
        }
