import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from backend.app.core.config import settings
from backend.app.database.session import engine, Base

# Import routers
from backend.app.api.auth import auth
from backend.app.api.project import project
from backend.app.api.dataset import dataset
from backend.app.api.preprocessing import preprocessing
from backend.app.api.models import models
from backend.app.api.evaluate import evaluate
from backend.app.api.reports import reports
from backend.app.api.ai import ai

# Create database tables
Base.metadata.create_all(bind=engine)

app = FastAPI(
    title=settings.PROJECT_NAME,
    description="AutoML Studio - AI Powered Machine Learning Platform API",
    version="1.0.0"
)

# Set up CORS middleware
origins = [
    "http://localhost:5173",  # Vite default port
    "http://localhost:3000",
    "http://127.0.0.1:5173",
    "http://127.0.0.1:3000",
    "*"
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register routers
app.include_router(auth.router, prefix="/api")
app.include_router(project.router, prefix="/api")
app.include_router(dataset.router, prefix="/api")
app.include_router(preprocessing.router, prefix="/api")
app.include_router(models.router, prefix="/api")
app.include_router(evaluate.router, prefix="/api")
app.include_router(reports.router, prefix="/api")
app.include_router(ai.router, prefix="/api")

@app.get("/")
def read_root():
    return {
        "status": "online",
        "message": f"Welcome to {settings.PROJECT_NAME} Backend API"
    }

if __name__ == "__main__":
    import os
    port = int(os.environ.get("PORT", 8000))
    reload_mode = False if os.environ.get("PORT") else True
    uvicorn.run("backend.main:app", host="0.0.0.0", port=port, reload=reload_mode)
