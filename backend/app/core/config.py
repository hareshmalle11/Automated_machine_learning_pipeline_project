import os
from dotenv import load_dotenv

load_dotenv()

class Settings:
    PROJECT_NAME: str = "AutoML Studio"
    SECRET_KEY: str = os.getenv("SECRET_KEY", "automl_studio_super_secret_key_change_me_in_production")
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = int(os.getenv("ACCESS_TOKEN_EXPIRE_MINUTES", 60 * 24 * 7))  # 7 days
    
    # Database
    DATABASE_URL: str = os.getenv("DATABASE_URL", "sqlite:///./automl_studio.db")
    
    # Groq API
    GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "")
    
    # Storage
    BASE_STORAGE_DIR: str = os.path.join(os.getcwd(), "storage")
    DATASET_DIR: str = os.path.join(BASE_STORAGE_DIR, "datasets")
    MODEL_DIR: str = os.path.join(BASE_STORAGE_DIR, "models")
    REPORT_DIR: str = os.path.join(BASE_STORAGE_DIR, "reports")
    CACHE_DIR: str = os.path.join(BASE_STORAGE_DIR, "cache")

settings = Settings()

# Ensure directories exist
for directory in [settings.BASE_STORAGE_DIR, settings.DATASET_DIR, settings.MODEL_DIR, settings.REPORT_DIR, settings.CACHE_DIR]:
    os.makedirs(directory, exist_ok=True)
