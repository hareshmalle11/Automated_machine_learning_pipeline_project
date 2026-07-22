import shap
import numpy as np
import pandas as pd
from typing import Dict, Any, List

class MLExplainability:
    @staticmethod
    def get_shap_explanations(model: Any, X_train: pd.DataFrame, X_val: pd.DataFrame) -> Dict[str, Any]:
        """
        Calculate SHAP global and local explanations.
        Returns a dict of summary statistics, ready for JSON serialization.
        """
        try:
            # SHAP explainer selection
            # TreeExplainer is preferred for trees, KernelExplainer/Explainer as fallback
            model_name = model.__class__.__name__
            is_tree = any(name in model_name for name in ["Tree", "Forest", "XGB", "LGBM", "CatBoost", "Boosting"])
            
            if is_tree:
                explainer = shap.TreeExplainer(model)
            else:
                # Use a small background dataset for KernelExplainer to speed up
                background = shap.kmeans(X_train, min(X_train.shape[0], 20)) if X_train.shape[0] > 20 else X_train
                explainer = shap.KernelExplainer(model.predict, background)

            # Compute SHAP values
            # For classification, shape can be (samples, features, classes) or (samples, features)
            if is_tree:
                shap_values = explainer.shap_values(X_val)
            else:
                shap_values = explainer.shap_values(X_val)

            # Normalize shap_values shape differences across scikit-learn/xgboost versions
            if isinstance(shap_values, list):
                # Multiclass output, take the first class or average magnitude
                shap_matrix = np.mean([np.abs(sv) for sv in shap_values], axis=0)
            elif len(shap_values.shape) == 3:
                # Multiclass 3D array: (samples, features, classes) -> average over classes
                shap_matrix = np.mean(np.abs(shap_values), axis=2)
            else:
                shap_matrix = shap_values

            # 1. Global Feature Importance (mean absolute SHAP value per feature)
            mean_shap = np.mean(np.abs(shap_matrix), axis=0)
            global_importance = []
            for col, val in zip(X_val.columns, mean_shap):
                global_importance.append({"feature": col, "importance": float(val)})
            
            # Sort descending
            global_importance = sorted(global_importance, key=lambda x: x["importance"], reverse=True)

            # 2. Local Sample Explanations (first 5 samples for visualization)
            local_explanations = []
            num_samples_to_explain = min(5, X_val.shape[0])
            
            # Expected/base value
            expected_value = float(
                explainer.expected_value[0] 
                if isinstance(explainer.expected_value, (list, np.ndarray)) 
                else explainer.expected_value
            )

            for idx in range(num_samples_to_explain):
                row_contribs = []
                for col_idx, col in enumerate(X_val.columns):
                    contrib_val = shap_matrix[idx, col_idx] if len(shap_matrix.shape) > 1 else shap_matrix[col_idx]
                    row_contribs.append({
                        "feature": col,
                        "value": float(X_val.iloc[idx, col_idx]),
                        "shap_value": float(contrib_val)
                    })
                
                # Sort local contribution by absolute shap value
                row_contribs = sorted(row_contribs, key=lambda x: abs(x["shap_value"]), reverse=True)
                local_explanations.append({
                    "sample_index": idx,
                    "expected_value": expected_value,
                    "contributions": row_contribs
                })

            return {
                "success": True,
                "global_importance": global_importance,
                "local_explanations": local_explanations
            }
            
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "global_importance": [],
                "local_explanations": []
            }
