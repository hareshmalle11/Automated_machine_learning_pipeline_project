from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session
from pydantic import BaseModel
from backend.app.database.session import get_db
from backend.app.models.models import Dataset, Project, User
from backend.app.api.deps import get_current_user
from backend.app.services.ai_service import AIService
import json

router = APIRouter(prefix="/ai", tags=["ai"])

class DatasetAIRequest(BaseModel):
    dataset_id: int

@router.post("/dataset-insights")
def get_dataset_ai_insights(
    payload: DatasetAIRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    dataset = db.query(Dataset)\
        .join(Project)\
        .filter(Dataset.id == payload.dataset_id, Project.user_id == current_user.id)\
        .first()
        
    if not dataset:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Dataset not found."
        )

    try:
        # Load dataset profile
        dataset_summary = json.loads(dataset.summary_json) if dataset.summary_json else {}
        
        # Inject metadata
        dataset_summary["filename"] = dataset.filename
        dataset_summary["health_score"] = dataset.health_score
        
        # Request insights
        insights = AIService.get_ai_insights("dataset_analysis", dataset_summary)
        return insights
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to generate AI insights: {str(e)}"
        )
