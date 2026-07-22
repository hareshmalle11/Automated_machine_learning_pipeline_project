from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session
from pydantic import BaseModel
from typing import List, Optional
import os
import json
from backend.app.database.session import get_db
from backend.app.models.models import Dataset, Project, User
from backend.app.schemas.schemas import DatasetResponse
from backend.app.api.deps import get_current_user
from backend.app.services.preprocessing_service import PreprocessingService
from backend.app.services.dataset_service import DatasetService

router = APIRouter(prefix="/preprocess", tags=["preprocess"])

class PreprocessRequest(BaseModel):
    dataset_id: int
    null_method: Optional[str] = None
    outlier_method: Optional[str] = None
    encoding_method: Optional[str] = None
    scaling_method: Optional[str] = None
    date_cols: Optional[List[str]] = None
    poly_cols: Optional[List[str]] = None
    poly_degree: int = 2
    log_cols: Optional[List[str]] = None
    drop_cols: Optional[List[str]] = None
    target_column: Optional[str] = None
    correlation_threshold: Optional[float] = None
    interaction_cols: Optional[List[str]] = None
    bin_cols: Optional[List[str]] = None
    bin_strategy: str = "uniform"
    bin_count: int = 5

@router.post("/run", response_model=DatasetResponse)
def run_preprocessing(
    payload: PreprocessRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    # Verify dataset ownership
    dataset = db.query(Dataset)\
        .join(Project)\
        .filter(Dataset.id == payload.dataset_id, Project.user_id == current_user.id)\
        .first()
    if not dataset:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Dataset not found"
        )

    # Preprocessed filename
    import time
    output_filename = f"preprocessed_{int(time.time())}_{dataset.filename}"

    try:
        # Run preprocessing
        res = PreprocessingService.preprocess_dataset(
            input_filepath=dataset.filepath,
            output_filename=output_filename,
            null_method=payload.null_method,
            outlier_method=payload.outlier_method,
            encoding_method=payload.encoding_method,
            scaling_method=payload.scaling_method,
            date_cols=payload.date_cols,
            poly_cols=payload.poly_cols,
            poly_degree=payload.poly_degree,
            log_cols=payload.log_cols,
            drop_cols=payload.drop_cols,
            target_column=payload.target_column,
            correlation_threshold=payload.correlation_threshold,
            interaction_cols=payload.interaction_cols,
            bin_cols=payload.bin_cols,
            bin_strategy=payload.bin_strategy,
            bin_count=payload.bin_count
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Preprocessing failed: {str(e)}"
        )

    # Profile preprocessed output
    try:
        analysis = DatasetService.analyze_dataset(res["output_filepath"])
    except Exception as e:
        if os.path.exists(res["output_filepath"]):
            os.remove(res["output_filepath"])
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to profile preprocessed dataset: {str(e)}"
        )

    # Save preprocessed dataset in DB
    processed_dataset = Dataset(
        filename=output_filename,
        filepath=res["output_filepath"],
        summary_json=json.dumps(analysis),
        health_score=analysis["health"]["score"],
        project_id=dataset.project_id
    )
    db.add(processed_dataset)
    db.commit()
    db.refresh(processed_dataset)
    return processed_dataset
