import importlib
from typing import Dict, Any, Type
from sklearn.base import BaseEstimator

# Regressors
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, AdaBoostRegressor, GradientBoostingRegressor

# Classifiers
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, AdaBoostClassifier, GradientBoostingClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier

# Clusterers
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.mixture import GaussianMixture

# Safe dynamic imports for XGBoost, LightGBM, CatBoost
def safe_import(module_name: str, class_name: str):
    try:
        module = importlib.import_module(module_name)
        return getattr(module, class_name)
    except Exception:
        return None

XGBRegressor = safe_import("xgboost", "XGBRegressor")
XGBClassifier = safe_import("xgboost", "XGBClassifier")

LGBMRegressor = safe_import("lightgbm", "LGBMRegressor")
LGBMClassifier = safe_import("lightgbm", "LGBMClassifier")

CatBoostRegressor = safe_import("catboost", "CatBoostRegressor")
CatBoostClassifier = safe_import("catboost", "CatBoostClassifier")


class ModelRegistry:
    @staticmethod
    def get_regression_models() -> Dict[str, Type[BaseEstimator]]:
        models = {
            "LinearRegression": LinearRegression,
            "Ridge": Ridge,
            "Lasso": Lasso,
            "SVR": SVR,
            "KNeighborsRegressor": KNeighborsRegressor,
            "DecisionTreeRegressor": DecisionTreeRegressor,
            "RandomForestRegressor": RandomForestRegressor,
            "ExtraTreesRegressor": ExtraTreesRegressor,
            "AdaBoostRegressor": AdaBoostRegressor,
            "GradientBoostingRegressor": GradientBoostingRegressor,
        }
        if XGBRegressor:
            models["XGBRegressor"] = XGBRegressor
        if LGBMRegressor:
            models["LGBMRegressor"] = LGBMRegressor
        if CatBoostRegressor:
            models["CatBoostRegressor"] = CatBoostRegressor
        return models

    @staticmethod
    def get_classification_models() -> Dict[str, Type[BaseEstimator]]:
        models = {
            "LogisticRegression": LogisticRegression,
            "SVC": SVC,
            "KNeighborsClassifier": KNeighborsClassifier,
            "DecisionTreeClassifier": DecisionTreeClassifier,
            "RandomForestClassifier": RandomForestClassifier,
            "ExtraTreesClassifier": ExtraTreesClassifier,
            "AdaBoostClassifier": AdaBoostClassifier,
            "GradientBoostingClassifier": GradientBoostingClassifier,
            "GaussianNB": GaussianNB,
            "MLPClassifier": MLPClassifier,
        }
        if XGBClassifier:
            models["XGBClassifier"] = XGBClassifier
        if LGBMClassifier:
            models["LGBMClassifier"] = LGBMClassifier
        if CatBoostClassifier:
            models["CatBoostClassifier"] = CatBoostClassifier
        return models

    @staticmethod
    def get_clustering_models() -> Dict[str, Type[BaseEstimator]]:
        return {
            "KMeans": KMeans,
            "DBSCAN": DBSCAN,
            "AgglomerativeClustering": AgglomerativeClustering,
            "GaussianMixture": GaussianMixture,
        }
