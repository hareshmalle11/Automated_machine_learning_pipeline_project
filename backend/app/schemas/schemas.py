from pydantic import BaseModel, EmailStr
from typing import Optional, List, Dict, Any
from datetime import datetime

# --- User Schemas ---
class UserBase(BaseModel):
    email: EmailStr

class UserCreate(UserBase):
    password: str

class UserResponse(UserBase):
    id: int
    is_active: bool
    created_at: datetime

    class Config:
        from_attributes = True

class Token(BaseModel):
    access_token: str
    token_type: str

class TokenData(BaseModel):
    user_id: Optional[str] = None


# --- Project Schemas ---
class ProjectBase(BaseModel):
    name: str
    description: Optional[str] = None

class ProjectCreate(ProjectBase):
    pass

class ProjectResponse(ProjectBase):
    id: int
    created_at: datetime
    user_id: int

    class Config:
        from_attributes = True


# --- Dataset Schemas ---
class DatasetResponse(BaseModel):
    id: int
    filename: str
    filepath: str
    summary_json: Optional[str] = None
    health_score: Optional[float] = None
    created_at: datetime
    project_id: int

    class Config:
        from_attributes = True


# --- Training Job Schemas ---
class TrainingJobCreate(BaseModel):
    dataset_id: int
    model_names: List[str]
    problem_type: str  # regression, classification, clustering
    target_column: Optional[str] = None
    cv_folds: int = 5
    test_size: float = 0.2
    scoring: Optional[str] = None
    parameters: Optional[Dict[str, Dict[str, Any]]] = None  # Model-specific parameters
    run_tuning: bool = False
    tuning_trials: int = 20

class TrainingJobResponse(BaseModel):
    id: int
    status: str
    model_name: Optional[str] = None
    parameters_json: Optional[str] = None
    metrics_json: Optional[str] = None
    error_message: Optional[str] = None
    duration: Optional[float] = None
    created_at: datetime
    project_id: int
    dataset_id: Optional[int] = None

    class Config:
        from_attributes = True


# --- Model Registry Schemas ---
class ModelRegistryResponse(BaseModel):
    id: int
    version: int
    filepath: str
    is_active: bool
    created_at: datetime
    training_job_id: int

    class Config:
        from_attributes = True


# --- Dashboard Schemas ---
class DashboardStats(BaseModel):
    total_projects: int
    total_datasets: int
    total_models: int
    total_jobs: int
    average_accuracy: float
    storage_used_bytes: int
    recent_jobs: List[Dict[str, Any]]
    recent_activities: List[Dict[str, Any]]
