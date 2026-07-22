import os
from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session
from pydantic import BaseModel
from backend.app.database.session import get_db
from backend.app.models.models import Report, TrainingJob, Dataset, Project, User, ModelRegistry
from backend.app.api.deps import get_current_user
from backend.app.services.report_service import ReportService
from backend.app.services.ai_service import AIService
import json

router = APIRouter(prefix="/reports", tags=["reports"])

class ReportGenerateRequest(BaseModel):
    training_job_id: int

@router.post("/generate")
def generate_report_endpoint(
    payload: ReportGenerateRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    # Verify training job ownership
    job = db.query(TrainingJob)\
        .join(Project)\
        .filter(TrainingJob.id == payload.training_job_id, Project.user_id == current_user.id)\
        .first()
        
    if not job:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Training Job not found."
        )

    if job.status != "completed":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Cannot generate report for an incomplete training run."
        )

    try:
        # Load associated Dataset
        dataset = db.query(Dataset).filter(Dataset.id == job.dataset_id).first()
        dataset_summary = json.loads(dataset.summary_json) if (dataset and dataset.summary_json) else {}
        dataset_summary["filename"] = dataset.filename if dataset else "Project Dataset"

        # Construct Preprocessing Summary
        preprocess_summary = {
            "initial_shape": dataset_summary.get("rows", 0),  # approximation
            "final_shape": dataset_summary.get("rows", 0),
            "imputed_nulls": "Applied" if dataset_summary.get("health", {}).get("warnings") else "None",
            "removed_outliers": "Applied" if dataset_summary.get("health", {}).get("warnings") else "None",
            "scaled_features": "Applied"
        }

        # Construct Training Summary
        results_list = []
        # Query all jobs inside this project to compile comparison
        all_jobs = db.query(TrainingJob)\
            .filter(TrainingJob.project_id == job.project_id, TrainingJob.status == "completed")\
            .all()
            
        for aj in all_jobs:
            score = 0.0
            if aj.metrics_json:
                metrics = json.loads(aj.metrics_json)
                score = metrics.get("Accuracy", metrics.get("R2", metrics.get("Silhouette", 0.0)))
            results_list.append({
                "model_name": aj.model_name,
                "primary_score": score
            })

        training_summary = {
            "winner_name": job.model_name,
            "results": results_list
        }

        # Fetch AI Insights
        ai_context = {
            "winner_name": job.model_name,
            "winner_score": float(json.loads(job.metrics_json).get("Accuracy", json.loads(job.metrics_json).get("R2", json.loads(job.metrics_json).get("Silhouette", 0.0)))) if job.metrics_json else 0.0,
            "problem_type": "supervised",
            "results": results_list
        }
        ai_insights = AIService.get_ai_insights("model_winner", ai_context)

        # Generate report
        report_filename = f"report_job_{job.id}_{int(time.time())}.pdf"
        filepath = ReportService.generate_report(
            output_filename=report_filename,
            project_name=job.project.name,
            dataset_summary=dataset_summary,
            preprocess_summary=preprocess_summary,
            training_summary=training_summary,
            ai_insights=ai_insights
        )

        # Save Report in Database
        report = Report(
            filepath=filepath,
            training_job_id=job.id
        )
        db.add(report)
        db.commit()
        db.refresh(report)

        return {
            "success": True,
            "report_id": report.id,
            "created_at": report.created_at.isoformat()
        }

    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Report generation failed: {str(e)}"
        )

import time

@router.get("/download/{report_id}")
def download_report(
    report_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    report = db.query(Report)\
        .join(TrainingJob)\
        .join(Project)\
        .filter(Report.id == report_id, Project.user_id == current_user.id)\
        .first()
        
    if not report or not os.path.exists(report.filepath):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Report not found or file has been deleted."
        )

    # Detect filename content type
    ext = os.path.splitext(report.filepath)[1]
    media_type = "application/pdf" if ext.lower() == ".pdf" else "text/html"
    download_name = f"AutoML_Report_{report.training_job.project.name}_{report.id}{ext}"
    
    return FileResponse(
        path=report.filepath,
        filename=download_name,
        media_type=media_type
    )
