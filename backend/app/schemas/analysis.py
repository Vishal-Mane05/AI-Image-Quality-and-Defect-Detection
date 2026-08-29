"""
Pydantic Schemas per PRD.md Section 7 API Specification
"""

from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any


class IssueDetail(BaseModel):
    type: str = Field(..., description="Type of issue: blur, underexposure, overexposure, noise, corruption, defect")
    severity: str = Field(..., description="Severity level: low, medium, high")
    confidence: float = Field(..., description="Model confidence score [0.0 - 1.0]")


class ImageStats(BaseModel):
    sharpness: float
    mean_brightness: float
    noise_estimate: float
    contrast: float
    saturation_mean: float


class Explanation(BaseModel):
    top_contributing_features: List[str]
    cnn_defect_confidence: float
    gradcam_overlay: Optional[str] = None


class AnalysisResponse(BaseModel):
    id: str
    filename: str
    quality_score: int = Field(..., ge=0, le=100)
    quality_label: str = Field(..., description="ACCEPTABLE, DEGRADED, or DEFECTIVE")
    issues: List[IssueDetail]
    image_stats: ImageStats
    explanation: Explanation
    created_at: str


class PaginatedAnalysesResponse(BaseModel):
    total: int
    page: int
    page_size: int
    items: List[AnalysisResponse]


class HealthResponse(BaseModel):
    status: str
    models_loaded: bool
    details: Dict[str, Any]
