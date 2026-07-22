from typing import Generator
from fastapi import Depends
from sqlalchemy.orm import Session
from backend.app.database.session import get_db
from backend.app.models.models import User

def get_current_user(
    db: Session = Depends(get_db)
) -> User:
    # Automatically get or create the default public user to bypass login/authentication
    user = db.query(User).filter(User.id == 1).first()
    if not user:
        user = User(
            id=1,
            email="public@automl.ai",
            hashed_password="dummy_password_not_used"
        )
        db.add(user)
        db.commit()
        db.refresh(user)
    return user
