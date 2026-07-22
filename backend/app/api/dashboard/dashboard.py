import os
from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session
from sqlalchemy import func
from typing import Dict, Any, List
from backend.app.database.session import get_db
from backend.app.models.models import Project, Dataset, TrainingJob, ModelRegistry, User
from backend.app.schemas.schemas import DashboardStats
from backend.app.api.deps import get_current_user
from backend.app.core.config import settings

router = APIRouter(prefix="/dashboard", tags=["dashboard"])

def get_dir_size(path: str) -> int:
    total = 0
    if not os.path.exists(path):
        return 0
    for entry in os.scandir(path):
        if entry.is_file():
            total += entry.stat().st_size
        elif entry.is_dir():
            total += get_dir_size(entry.path)
    return total

@router.get("/stats", response_model=DashboardStats)
def get_dashboard_stats(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    # Fetch projects count
    projects = db.query(Project).filter(Project.user_id == current_user.id).all()
    project_ids = [p.id for p in projects]
    total_projects = len(projects)

    if not project_ids:
        return {
            "total_projects": 0,
            "total_datasets": 0,
            "total_models": 0,
            "total_jobs": 0,
            "average_accuracy": 0.0,
            "storage_used_bytes": 0,
            "recent_jobs": [],
            "recent_activities": []
        }

    # Datasets count
    total_datasets = db.query(Dataset).filter(Dataset.project_id.in_(project_ids)).count()

    # Training Jobs
    total_jobs = db.query(TrainingJob).filter(TrainingJob.project_id.in_(project_ids)).count()
    
    # Models count
    total_models = db.query(ModelRegistry)\
        .join(TrainingJob)\
        .filter(TrainingJob.project_id.in_(project_ids))\
        .count()

    # Average Accuracy (Classification) or R2 (Regression)
    completed_jobs = db.query(TrainingJob)\
        .filter(TrainingJob.project_id.in_(project_ids), TrainingJob.status == "completed")\
        .all()
    
    accuracy_scores = []
    for job in completed_jobs:
        if job.metrics_json:
            try:
                metrics = json.loads(job.metrics_json)
                # Fallback to check common score metrics
                for score_key in ["Accuracy", "Test Accuracy", "R2", "Test Score"]:
                    if score_key in metrics:
                        accuracy_scores.append(metrics[score_key])
                        break
            except Exception:
                pass

    avg_accuracy = float(np.mean(accuracy_scores)) if accuracy_scores else 0.0

    # Local Storage Consumption
    storage_size = get_dir_size(settings.BASE_STORAGE_DIR)

    # Recent Training runs
    recent_jobs = db.query(TrainingJob)\
        .filter(TrainingJob.project_id.in_(project_ids))\
        .order_by(TrainingJob.created_at.desc())\
        .limit(5)\
        .all()
        
    recent_jobs_list = []
    for j in recent_jobs:
        recent_jobs_list.append({
            "id": j.id,
            "status": j.status,
            "model_name": j.model_name,
            "created_at": j.created_at.isoformat(),
            "duration": j.duration
        })

    # Recent activities log
    recent_activities = []
    # Add project creation events
    for p in projects[:3]:
        recent_activities.append({
            "type": "project",
            "message": f"Project '{p.name}' created.",
            "timestamp": p.created_at.isoformat()
        })
    # Add dataset uploads
    datasets = db.query(Dataset).filter(Dataset.project_id.in_(project_ids)).order_by(Dataset.created_at.desc()).limit(3).all()
    for d in datasets:
        recent_activities.append({
            "type": "dataset",
            "message": f"Dataset '{d.filename}' uploaded.",
            "timestamp": d.created_at.isoformat()
        })

    recent_activities = sorted(recent_activities, key=lambda x: x["timestamp"], reverse=True)[:5]

    import json
    import numpy as np

    return {
        "total_projects": total_projects,
        "total_datasets": total_datasets,
        "total_models": total_models,
        "total_jobs": total_jobs,
        "average_accuracy": avg_accuracy,
        "storage_used_bytes": storage_size,
        "recent_jobs": recent_jobs_list,
        "recent_activities": recent_activities
    }
