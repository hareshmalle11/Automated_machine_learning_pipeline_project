import numpy as np
from typing import Dict, Any, List, Optional
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score, roc_curve,
    mean_absolute_error, mean_squared_error, r2_score,
    silhouette_score, davies_bouldin_score, calinski_harabasz_score
)

class MLEvaluator:
    @staticmethod
    def evaluate_regression(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        mae = float(mean_absolute_error(y_true, y_pred))
        mse = float(mean_squared_error(y_true, y_pred))
        rmse = float(np.sqrt(mse))
        r2 = float(r2_score(y_true, y_pred))
        
        # Mean Absolute Percentage Error (avoid division by zero)
        epsilon = 1e-6
        mape = float(np.mean(np.abs((y_true - y_pred) / (y_true + epsilon))) * 100)
        
        return {
            "MAE": mae,
            "MSE": mse,
            "RMSE": rmse,
            "R2": r2,
            "MAPE": mape
        }

    @staticmethod
    def evaluate_classification(
        y_true: np.ndarray, 
        y_pred: np.ndarray, 
        y_prob: Optional[np.ndarray] = None
    ) -> Dict[str, Any]:
        classes = np.unique(y_true)
        is_binary = len(classes) == 2
        avg_method = "binary" if is_binary else "weighted"
        
        accuracy = float(accuracy_score(y_true, y_pred))
        precision = float(precision_score(y_true, y_pred, average=avg_method, zero_division=0))
        recall = float(recall_score(y_true, y_pred, average=avg_method, zero_division=0))
        f1 = float(f1_score(y_true, y_pred, average=avg_method, zero_division=0))
        
        cm = confusion_matrix(y_true, y_pred).tolist()
        
        # ROC AUC computation
        roc_auc = None
        roc_curve_data = []
        if y_prob is not None:
            try:
                if is_binary:
                    # For binary class, y_prob might be 1D or 2D (take column 1)
                    if len(y_prob.shape) > 1 and y_prob.shape[1] == 2:
                        y_prob_eval = y_prob[:, 1]
                    else:
                        y_prob_eval = y_prob
                    roc_auc = float(roc_auc_score(y_true, y_prob_eval))
                    fpr, tpr, thresholds = roc_curve(y_true, y_prob_eval)
                    # Downsample curve data for performance
                    step = max(1, len(fpr) // 50)
                    roc_curve_data = [
                        {"fpr": float(f), "tpr": float(t), "threshold": float(th)} 
                        for f, t, th in zip(fpr[::step], tpr[::step], thresholds[::step])
                    ]
                else:
                    roc_auc = float(roc_auc_score(y_true, y_prob, multi_class="ovr", average="weighted"))
            except Exception:
                pass
                
        return {
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1": f1,
            "ConfusionMatrix": cm,
            "ROCAUC": roc_auc,
            "ROCCurve": roc_curve_data
        }

    @staticmethod
    def evaluate_clustering(X: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
        n_clusters = len(np.unique(labels))
        # Silhouette and metrics require at least 2 clusters and less than total samples
        if 1 < n_clusters < len(X):
            silhouette = float(silhouette_score(X, labels))
            db_index = float(davies_bouldin_score(X, labels))
            calinski = float(calinski_harabasz_score(X, labels))
        else:
            silhouette = 0.0
            db_index = 0.0
            calinski = 0.0
            
        return {
            "Silhouette": silhouette,
            "DaviesBouldin": db_index,
            "CalinskiHarabasz": calinski,
            "NumClusters": n_clusters
        }
