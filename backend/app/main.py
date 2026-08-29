"""
FastAPI Main Application Entrypoint
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.app.api.endpoints import router as api_router, get_pipeline
from backend.app.db.database import init_db

app = FastAPI(
    title="AI Image Quality & Defect Detection API",
    description="Automated ML/DL Hybrid Assessment of Visual Quality, Artifacts, and Defect Explanations",
    version="1.0.0"
)

# Enable CORS for React Frontend (Local and Containerized)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.on_event("startup")
def on_startup():
    # 1. Initialize DB schema
    init_db()
    # 2. Warm up and verify models on startup
    try:
        get_pipeline()
        print("Model pipelines initialized and cached successfully on startup.")
    except Exception as e:
        print(f"Warning: Model pipeline preload failed: {e}")

# Register API Router
app.include_router(api_router)


@app.get("/")
def root():
    return {
        "message": "AI Image Quality & Defect Detection API is running.",
        "docs": "/docs",
        "health": "/api/health"
    }
