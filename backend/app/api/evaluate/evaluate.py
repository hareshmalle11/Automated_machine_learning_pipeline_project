import os
import json
import pandas as pd
import numpy as np
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session
from pydantic import BaseModel
from typing import Dict, Any, List, Optional
from backend.app.database.session import get_db
from backend.app.models.models import ModelRegistry, Dataset, TrainingJob, Project, User
from backend.app.api.deps import get_current_user
from backend.app.services.evaluation_service import EvaluationService
from backend.app.services.dataset_service import DatasetService
from backend.app.ml.evaluation.evaluation import MLEvaluator
from backend.app.services.visualization_service import VisualizationService

router = APIRouter(prefix="/evaluate", tags=["evaluate"])

class PredictionRequest(BaseModel):
    model_id: int
    dataset_id: int

class CustomInputRequest(BaseModel):
    model_id: int
    input_data: Dict[str, Any]

@router.post("/predict")
def predict_dataset_endpoint(
    payload: PredictionRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    model = db.query(ModelRegistry)\
        .join(TrainingJob)\
        .join(Project)\
        .filter(ModelRegistry.id == payload.model_id, Project.user_id == current_user.id)\
        .first()
    dataset = db.query(Dataset)\
        .join(Project)\
        .filter(Dataset.id == payload.dataset_id, Project.user_id == current_user.id)\
        .first()
        
    if not model or not dataset:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Model or Dataset not found."
        )

    try:
        # Load dataset
        df = DatasetService.load_df(dataset.filepath)
        bundle = EvaluationService.load_model_bundle(model.filepath)
        target_col = bundle.get("target_column")
        problem_type = bundle.get("problem_type", "supervised")

        # Run predictions
        y_pred = EvaluationService.predict(model.filepath, df)

        metrics = {}
        confusion_matrix_image = None
        pca_cluster_image = None

        # Check if actual target values exist in data to run evaluation
        if target_col and target_col in df.columns:
            y_true = df[target_col]
            
            # If label encoder exists, target in df may be raw strings which need encoding
            label_encoder = bundle.get("label_encoder")
            if label_encoder is not None:
                # If values in y_true are not yet encoded, encode them
                try:
                    if not np.issubdtype(y_true.dtype, np.number):
                        y_true = label_encoder.transform(y_true.astype(str))
                except Exception:
                    pass

            if problem_type == "classification":
                # Get probabilities if possible
                y_prob = None
                model_obj = bundle["model"]
                prepared_X = EvaluationService._prepare_features(df, bundle["feature_columns"], target_col)
                if hasattr(model_obj, "predict_proba"):
                    y_prob = model_obj.predict_proba(prepared_X)
                
                metrics = MLEvaluator.evaluate_classification(y_true, y_pred, y_prob)
                
                # Generate base64 confusion matrix
                import matplotlib
                matplotlib.use("Agg")
                import matplotlib.pyplot as plt
                import seaborn as sns
                
                fig, ax = plt.subplots(figsize=(6, 5))
                sns.heatmap(metrics["ConfusionMatrix"], annot=True, fmt="d", cmap="Blues", ax=ax)
                ax.set_ylabel("Actual")
                ax.set_xlabel("Predicted")
                ax.set_title("Confusion Matrix")
                
                buf = io.BytesIO()
                fig.savefig(buf, format="png", bbox_inches="tight")
                buf.seek(0)
                confusion_matrix_image = base64.b64encode(buf.read()).decode("utf-8")
                plt.close(fig)
            else:
                metrics = MLEvaluator.evaluate_regression(y_true, y_pred)
        elif problem_type == "clustering":
            # For clustering, we evaluate based on silhouette
            prepared_X = EvaluationService._prepare_features(df, bundle["feature_columns"])
            metrics = MLEvaluator.evaluate_clustering(prepared_X.values, y_pred)
            pca_cluster_image = VisualizationService.plot_clusters_pca(df, y_pred)

        import io
        import base64

        # Return predictions list (JSON serializable)
        preds_list = [float(p) if isinstance(p, (np.floating, float)) else int(p) if isinstance(p, (np.integer, int)) else str(p) for p in y_pred]
        
        return {
            "success": True,
            "predictions": preds_list[:100],  # Return first 100 preview
            "metrics": metrics,
            "confusion_matrix_image": confusion_matrix_image,
            "pca_cluster_image": pca_cluster_image
        }
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Prediction evaluation failed: {str(e)}"
        )

@router.post("/predict-custom")
def predict_custom_input_endpoint(
    payload: CustomInputRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    model = db.query(ModelRegistry)\
        .join(TrainingJob)\
        .join(Project)\
        .filter(ModelRegistry.id == payload.model_id, Project.user_id == current_user.id)\
        .first()
        
    if not model:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Model not found."
        )

    try:
        pred_val = EvaluationService.predict_single(model.filepath, payload.input_data)
        # Convert numpy types to native types
        if isinstance(pred_val, (np.floating, float)):
            pred_val = float(pred_val)
        elif isinstance(pred_val, (np.integer, int)):
            pred_val = int(pred_val)
        else:
            pred_val = str(pred_val)
            
        return {"prediction": pred_val}
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Prediction failed: {str(e)}"
        )

@router.get("/explain/{model_id}/dataset/{dataset_id}")
def explain_model_endpoint(
    model_id: int,
    dataset_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    model = db.query(ModelRegistry)\
        .join(TrainingJob)\
        .join(Project)\
        .filter(ModelRegistry.id == model_id, Project.user_id == current_user.id)\
        .first()
    dataset = db.query(Dataset)\
        .join(Project)\
        .filter(Dataset.id == dataset_id, Project.user_id == current_user.id)\
        .first()
        
    if not model or not dataset:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Model or Dataset not found."
        )

    res = EvaluationService.explain_model(model.filepath, dataset.filepath)
    if not res.get("success"):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"SHAP explanation failed: {res.get('error')}"
        )
    return res
