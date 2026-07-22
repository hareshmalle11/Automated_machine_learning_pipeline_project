import os
import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional
from backend.app.core.config import settings
from backend.app.utils import load_object
from backend.app.ml.explainability.explainability import MLExplainability

class EvaluationService:
    @staticmethod
    def load_model_bundle(model_path: str) -> Dict[str, Any]:
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model artifact not found: {model_path}")
        return load_object(model_path)

    @staticmethod
    def _prepare_features(input_df: pd.DataFrame, feature_columns: List[str], target_column: Optional[str] = None) -> pd.DataFrame:
        feature_df = input_df.copy()
        if target_column and target_column in feature_df.columns:
            feature_df = feature_df.drop(columns=[target_column])
        
        # Get dummies to match feature_columns encoding
        encoded = pd.get_dummies(feature_df, drop_first=False)
        aligned = encoded.reindex(columns=feature_columns, fill_value=0)
        return aligned

    @staticmethod
    def predict(model_path: str, input_df: pd.DataFrame) -> np.ndarray:
        """
        Generate predictions using the loaded model bundle.
        """
        bundle = EvaluationService.load_model_bundle(model_path)
        model = bundle["model"]
        feature_columns = bundle["feature_columns"]
        target_column = bundle["target_column"]
        label_encoder = bundle.get("label_encoder")

        prepared_X = EvaluationService._prepare_features(input_df, feature_columns, target_column)
        
        # Predict clusters using wrapper if it's clustering and model has no predict
        if bundle.get("problem_type") == "clustering" and hasattr(model, "predict_wrapper"):
            predictions = model.predict_wrapper.predict(prepared_X)
        else:
            predictions = model.predict(prepared_X)

        # Inverse transform if target was label encoded
        if label_encoder is not None:
            predictions = label_encoder.inverse_transform(predictions)
            
        return predictions

    @staticmethod
    def predict_single(model_path: str, input_data: Dict[str, Any]) -> Any:
        input_df = pd.DataFrame([input_data])
        preds = EvaluationService.predict(model_path, input_df)
        return preds[0]

    @staticmethod
    def explain_model(model_path: str, dataset_path: str) -> Dict[str, Any]:
        """
        Loads the model and a dataset, and generates SHAP summary and waterfall explainers.
        """
        bundle = EvaluationService.load_model_bundle(model_path)
        model = bundle["model"]
        feature_columns = bundle["feature_columns"]
        target_column = bundle["target_column"]
        
        df = pd.read_csv(dataset_path)
        
        # Split features
        prepared_X = EvaluationService._prepare_features(df, feature_columns, target_column)
        
        # Use a subset of the dataset (first 50 samples) for explanation to run fast
        X_val = prepared_X.head(50)
        X_train = prepared_X
        
        explain_res = MLExplainability.get_shap_explanations(model, X_train, X_val)
        return explain_res
