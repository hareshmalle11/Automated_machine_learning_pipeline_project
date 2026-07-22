import os
import json
import time
from fastapi import APIRouter, Depends, HTTPException, BackgroundTasks, status
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session
from typing import List, Dict, Any, Optional
from backend.app.database.session import get_db
from backend.app.models.models import Dataset, Project, TrainingJob, ModelRegistry, User
from backend.app.schemas.schemas import TrainingJobCreate, TrainingJobResponse, ModelRegistryResponse
from backend.app.api.deps import get_current_user
from backend.app.services.training_service import TrainingService

router = APIRouter(prefix="/models", tags=["models"])

def background_train_task(
    job_id: int,
    dataset_path: str,
    problem_type: str,
    model_names: List[str],
    target_column: Optional[str],
    test_size: float,
    cv_folds: int,
    scoring: Optional[str],
    run_tuning: bool,
    tuning_trials: int,
    db_session_maker
):
    db = db_session_maker()
    job = db.query(TrainingJob).filter(TrainingJob.id == job_id).first()
    if not job:
        db.close()
        return

    start_time = time.perf_counter()
    try:
        res = TrainingService.train_models(
            dataset_path=dataset_path,
            problem_type=problem_type,
            model_names=model_names,
            target_column=target_column,
            test_size=test_size,
            cv_folds=cv_folds,
            scoring=scoring,
            run_tuning=run_tuning,
            tuning_trials=tuning_trials
        )
        
        duration = time.perf_counter() - start_time
        
        # Locate the winning model metadata
        winner_name = res["winner_name"]
        winner_score = res["winner_score"]
        winner_filepath = res["model_filepath"]
        
        # Load winner metrics
        winner_result = next(r for r in res["results"] if r["model_name"] == winner_name)
        metrics_json = json.dumps(winner_result["metrics"])
        
        # Update Training Job
        job.status = "completed"
        job.model_name = winner_name
        job.parameters_json = json.dumps(winner_result["metrics"]["Parameters"])
        job.metrics_json = metrics_json
        job.duration = float(duration)
        db.commit()

        # Add to Model Registry
        # Get count of previous models for versioning
        version_count = db.query(ModelRegistry)\
            .join(TrainingJob)\
            .filter(TrainingJob.project_id == job.project_id)\
            .count()
            
        registry_entry = ModelRegistry(
            version=version_count + 1,
            filepath=winner_filepath,
            is_active=True,
            training_job_id=job.id
        )
        db.add(registry_entry)
        db.commit()

    except Exception as e:
        duration = time.perf_counter() - start_time
        job.status = "failed"
        job.error_message = str(e)
        job.duration = float(duration)
        db.commit()
    finally:
        db.close()

@router.post("/train", response_model=TrainingJobResponse)
def train_models_endpoint(
    payload: TrainingJobCreate,
    background_tasks: BackgroundTasks,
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

    # Initialize Training Job in SQLite
    job = TrainingJob(
        status="training",
        project_id=dataset.project_id,
        dataset_id=dataset.id
    )
    db.add(job)
    db.commit()
    db.refresh(job)

    # Send training execution to background worker threads
    from backend.app.database.session import SessionLocal
    background_tasks.add_task(
        background_train_task,
        job_id=job.id,
        dataset_path=dataset.filepath,
        problem_type=payload.problem_type,
        model_names=payload.model_names,
        target_column=payload.target_column,
        test_size=payload.test_size,
        cv_folds=payload.cv_folds,
        scoring=payload.scoring,
        run_tuning=payload.run_tuning,
        tuning_trials=payload.tuning_trials,
        db_session_maker=SessionLocal
    )

    return job

@router.get("/jobs/{project_id}", response_model=List[TrainingJobResponse])
def list_training_jobs(
    project_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    # Verify project
    project = db.query(Project).filter(Project.id == project_id, Project.user_id == current_user.id).first()
    if not project:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Project not found"
        )
    return db.query(TrainingJob).filter(TrainingJob.project_id == project_id).order_by(TrainingJob.created_at.desc()).all()

@router.get("/registry/{project_id}", response_model=List[ModelRegistryResponse])
def get_model_registry(
    project_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    # Verify project
    project = db.query(Project).filter(Project.id == project_id, Project.user_id == current_user.id).first()
    if not project:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Project not found"
        )
        
    return db.query(ModelRegistry)\
        .join(TrainingJob)\
        .filter(TrainingJob.project_id == project_id)\
        .order_by(ModelRegistry.created_at.desc())\
        .all()

@router.delete("/registry/{model_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_model_from_registry(
    model_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    model = db.query(ModelRegistry)\
        .join(TrainingJob)\
        .join(Project)\
        .filter(ModelRegistry.id == model_id, Project.user_id == current_user.id)\
        .first()
        
    if not model:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Model not found"
        )

    # Delete pickle file
    if os.path.exists(model.filepath):
        try:
            os.remove(model.filepath)
        except Exception:
            pass

    db.delete(model)
    db.commit()
    return None

@router.get("/download/{model_id}")
def download_model(
    model_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    model = db.query(ModelRegistry)\
        .join(TrainingJob)\
        .join(Project)\
        .filter(ModelRegistry.id == model_id, Project.user_id == current_user.id)\
        .first()
        
    if not model or not os.path.exists(model.filepath):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Model file not found or deleted."
        )
        
    filename = f"model_v{model.version}_{model.training_job.model_name}.pkl"
    return FileResponse(
        path=model.filepath,
        filename=filename,
        media_type="application/octet-stream"
    )
