"""
SQLAlchemy Database Setup & Analysis Model per PRD.md Section 8
"""

import os
import json
from datetime import datetime
from pathlib import Path
from sqlalchemy import create_engine, Column, String, Integer, DateTime, Text
from sqlalchemy.orm import declarative_base, sessionmaker, Session

DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./imaging_assessment.db")

engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False} if "sqlite" in DATABASE_URL else {}
)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


class AnalysisRecord(Base):
    """
    SQLite table `analyses`: id, filename, quality_score, quality_label,
    issues (JSON), image_stats (JSON), explanation (JSON), created_at.
    """
    __tablename__ = "analyses"

    id = Column(String(64), primary_key=True, index=True)
    filename = Column(String(255), nullable=False)
    quality_score = Column(Integer, nullable=False)
    quality_label = Column(String(32), nullable=False)
    issues = Column(Text, nullable=False)        # JSON string
    image_stats = Column(Text, nullable=False)   # JSON string
    explanation = Column(Text, nullable=False)   # JSON string
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    def to_dict(self):
        return {
            "id": self.id,
            "filename": self.filename,
            "quality_score": self.quality_score,
            "quality_label": self.quality_label,
            "issues": json.loads(self.issues),
            "image_stats": json.loads(self.image_stats),
            "explanation": json.loads(self.explanation),
            "created_at": self.created_at.isoformat() if self.created_at else datetime.utcnow().isoformat()
        }


def init_db():
    """Initializes tables on startup (create-if-not-exists)"""
    Base.metadata.create_all(bind=engine)


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
