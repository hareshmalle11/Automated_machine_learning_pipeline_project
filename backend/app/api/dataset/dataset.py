import os
import json
from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, Form, status
from sqlalchemy.orm import Session
from typing import List, Dict, Any, Optional
from backend.app.database.session import get_db
from backend.app.models.models import Dataset, Project, User
from backend.app.schemas.schemas import DatasetResponse
from backend.app.api.deps import get_current_user
from backend.app.services.dataset_service import DatasetService
from backend.app.services.visualization_service import VisualizationService
from backend.app.core.config import settings

router = APIRouter(prefix="/datasets", tags=["datasets"])

@router.post("/upload", response_model=DatasetResponse, status_code=status.HTTP_201_CREATED)
async def upload_dataset(
    project_id: int = Form(...),
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    # Verify project ownership
    project = db.query(Project).filter(Project.id == project_id, Project.user_id == current_user.id).first()
    if not project:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Project not found"
        )

    # Save raw file to storage
    file_ext = os.path.splitext(file.filename)[1]
    if file_ext.lower() not in [".csv", ".xlsx", ".xls", ".parquet"]:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Unsupported file extension. Upload CSV, Excel or Parquet."
        )

    # Make unique filename
    import time
    saved_filename = f"{int(time.time())}_{file.filename}"
    filepath = os.path.join(settings.DATASET_DIR, saved_filename)

    try:
        content = await file.read()
        with open(filepath, "wb") as f:
            f.write(content)
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to save file: {str(e)}"
        )

    # Profile dataset
    try:
        analysis = DatasetService.analyze_dataset(filepath)
    except Exception as e:
        # Cleanup file if profile fails
        if os.path.exists(filepath):
            os.remove(filepath)
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Unable to parse or profile dataset: {str(e)}"
        )

    # Save to Database
    dataset = Dataset(
        filename=file.filename,
        filepath=filepath,
        summary_json=json.dumps(analysis),
        health_score=analysis["health"]["score"],
        project_id=project_id
    )
    db.add(dataset)
    db.commit()
    db.refresh(dataset)
    return dataset

@router.get("/{dataset_id}", response_model=DatasetResponse)
def get_dataset(
    dataset_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    dataset = db.query(Dataset)\
        .join(Project)\
        .filter(Dataset.id == dataset_id, Project.user_id == current_user.id)\
        .first()
    if not dataset:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Dataset not found"
        )
    return dataset

@router.get("/{dataset_id}/preview")
def get_dataset_preview(
    dataset_id: int,
    limit: int = 50,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    dataset = db.query(Dataset)\
        .join(Project)\
        .filter(Dataset.id == dataset_id, Project.user_id == current_user.id)\
        .first()
    if not dataset:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Dataset not found"
        )
    
    df = DatasetService.load_df(dataset.filepath)
    preview_df = df.head(limit)
    # Replace NaN with None so it converts to JSON null correctly
    preview_df = preview_df.replace({np.nan: None})
    return {
        "columns": df.columns.tolist(),
        "data": preview_df.to_dict(orient="records"),
        "total_rows": len(df)
    }

import numpy as np

@router.get("/{dataset_id}/heatmap")
def get_correlation_heatmap(
    dataset_id: int,
    target_column: Optional[str] = None,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    dataset = db.query(Dataset)\
        .join(Project)\
        .filter(Dataset.id == dataset_id, Project.user_id == current_user.id)\
        .first()
    if not dataset:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Dataset not found"
        )
        
    df = DatasetService.load_df(dataset.filepath)
    img_b64 = VisualizationService.plot_correlation_heatmap(df, target_column)
    if not img_b64:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Could not generate heatmap (no numeric columns or insufficient data)."
        )
    return {"heatmap_image": img_b64}

@router.get("/{dataset_id}/plot/{col_name}")
def get_column_plot(
    dataset_id: int,
    col_name: str,
    plot_type: str = "histogram",  # histogram, boxplot
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    dataset = db.query(Dataset)\
        .join(Project)\
        .filter(Dataset.id == dataset_id, Project.user_id == current_user.id)\
        .first()
    if not dataset:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Dataset not found"
        )
        
    df = DatasetService.load_df(dataset.filepath)
    
    if plot_type == "boxplot":
        img_b64 = VisualizationService.plot_boxplot(df, col_name)
    else:
        img_b64 = VisualizationService.plot_histogram(df, col_name)
        
    if not img_b64:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unable to generate {plot_type} plot for column: {col_name}."
        )
        
    return {"plot_image": img_b64}
