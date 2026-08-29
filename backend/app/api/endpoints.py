"""
FastAPI Router for Analysis Endpoints per PRD.md Section 7

Endpoints:
- POST /api/analyze: Image upload, validation, asynchronous threadpool inference, DB save, JSON response
- GET /api/analyses: List past analyses (paginated)
- GET /api/analyses/{id}: Retrieve past analysis by UUID
- GET /api/health: Health check endpoint verifying model state and DB connectivity
"""

import os
import io
import uuid
import json
import asyncio
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from fastapi import APIRouter, UploadFile, File, HTTPException, Depends, Query, status
from sqlalchemy.orm import Session
from typing import List, Optional

from backend.app.db.database import get_db, AnalysisRecord
from backend.app.schemas.analysis import AnalysisResponse, PaginatedAnalysesResponse, HealthResponse
from backend.app.ml.fusion_pipeline import QualityAssessmentPipeline

router = APIRouter(prefix="/api", tags=["Analysis"])

# Threadpool for CPU-bound model inference to avoid blocking the async event loop (AGENT_RULES.md Section 5)
inference_executor = ThreadPoolExecutor(max_workers=2)

# Global pipeline instance (loaded at startup)
pipeline_instance: Optional[QualityAssessmentPipeline] = None

# Allowed MIME types and size limits
ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png", "image/webp", "image/bmp"}
MAX_FILE_SIZE_BYTES = 20 * 1024 * 1024  # 20 MB max


def get_pipeline() -> QualityAssessmentPipeline:
    global pipeline_instance
    if pipeline_instance is None:
        try:
            pipeline_instance = QualityAssessmentPipeline()
        except Exception as e:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=f"Model pipeline initialization error: {str(e)}"
            )
    return pipeline_instance


@router.post(
    "/analyze",
    response_model=AnalysisResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Analyze uploaded image for quality, defect detection, and explainability"
)
async def analyze_image_endpoint(
    file: UploadFile = File(...),
    db: Session = Depends(get_db)
):
    # 1. Validate MIME type header
    if file.content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Unsupported file format '{file.content_type}'. Allowed: {list(ALLOWED_CONTENT_TYPES)}"
        )

    # 2. Stream-read file with hard byte limit to prevent memory exhaustion before decoding
    chunk_size = 1024 * 1024  # 1MB chunks
    contents_bytearray = bytearray()
    total_bytes = 0

    try:
        while chunk := await file.read(chunk_size):
            total_bytes += len(chunk)
            if total_bytes > MAX_FILE_SIZE_BYTES:
                raise HTTPException(
                    status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                    detail=f"File exceeds maximum allowed size of {MAX_FILE_SIZE_BYTES // (1024*1024)}MB."
                )
            contents_bytearray.extend(chunk)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Failed to read uploaded file: {str(e)}"
        )

    contents = bytes(contents_bytearray)

    if len(contents) == 0:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Uploaded file is empty (0 bytes)."
        )

    # 3. Validate image magic bytes, integrity, and decompression bomb pixel limits
    try:
        from PIL import Image
        bio = io.BytesIO(contents)
        with Image.open(bio) as img:
            # Check maximum allowed decoded pixels (default 89,478,485 or custom 25,000,000)
            if img.width * img.height > 25_000_000 or max(img.width, img.height) > 8192:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail=f"Image dimensions ({img.width}x{img.height}) exceed maximum allowed dimension limits (max 8192px / 25M pixels)."
                )
            img.verify()
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Invalid image content or corrupted headers: {str(e)}"
        )

    # Sanitize uploaded filename to prevent directory traversal
    raw_filename = file.filename or "uploaded_image.jpg"
    safe_filename = os.path.basename(raw_filename).replace("\\", "").replace("/", "")

    # 4. Offload CPU-bound inference to thread pool
    pipeline = get_pipeline()
    loop = asyncio.get_event_loop()
    try:
        result = await loop.run_in_executor(
            inference_executor,
            pipeline.analyze_image,
            contents,
            safe_filename
        )
    except ValueError as ve:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Unreadable or corrupted image file: {str(ve)}"
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Internal inference error: {str(e)}"
        )

    # 4. Persist to SQLite database
    analysis_id = str(uuid.uuid4())
    record = AnalysisRecord(
        id=analysis_id,
        filename=result["filename"],
        quality_score=result["quality_score"],
        quality_label=result["quality_label"],
        issues=json.dumps(result["issues"]),
        image_stats=json.dumps(result["image_stats"]),
        explanation=json.dumps(result["explanation"]),
        created_at=datetime.utcnow()
    )
    
    try:
        db.add(record)
        db.commit()
        db.refresh(record)
    except Exception as e:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Database persistence error: {str(e)}"
        )

    response_data = record.to_dict()
    return response_data


@router.get(
    "/analyses",
    response_model=PaginatedAnalysesResponse,
    summary="List past image quality assessments"
)
def list_analyses_endpoint(
    page: int = Query(1, ge=1, description="Page number"),
    page_size: int = Query(10, ge=1, le=100, description="Items per page"),
    db: Session = Depends(get_db)
):
    offset = (page - 1) * page_size
    total = db.query(AnalysisRecord).count()
    records = (
        db.query(AnalysisRecord)
        .order_by(AnalysisRecord.created_at.desc())
        .offset(offset)
        .limit(page_size)
        .all()
    )

    items = [r.to_dict() for r in records]
    return {
        "total": total,
        "page": page,
        "page_size": page_size,
        "items": items
    }


@router.get(
    "/analyses/{analysis_id}",
    response_model=AnalysisResponse,
    summary="Retrieve single analysis by UUID"
)
def get_analysis_endpoint(
    analysis_id: str,
    db: Session = Depends(get_db)
):
    record = db.query(AnalysisRecord).filter(AnalysisRecord.id == analysis_id).first()
    if not record:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Analysis with ID '{analysis_id}' not found."
        )
    return record.to_dict()


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Application Health and Model Loading Status"
)
def health_endpoint(db: Session = Depends(get_db)):
    """
    Health check verifying database connection and model artifact accessibility.
    """
    db_ok = False
    try:
        from sqlalchemy import text
        db.execute(text("SELECT 1"))
        db_ok = True
    except Exception:
        db_ok = False

    models_ok = False
    details = {}
    try:
        pipe = get_pipeline()
        models_ok = (pipe.classical_pipe.label_clf is not None) and (pipe.cnn_pipe.model is not None)
        details = {
            "classical_model": "loaded",
            "cnn_defect_model": "loaded",
            "device": str(pipe.cnn_pipe.device),
            "database": "connected" if db_ok else "disconnected"
        }
    except Exception as e:
        details = {"error": str(e)}

    status_str = "healthy" if (db_ok and models_ok) else "degraded"
    return {
        "status": status_str,
        "models_loaded": models_ok,
        "details": details
    }
