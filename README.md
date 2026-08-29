# QualiSight AI — Automated Visual Quality Assessment & Anomaly Detection Pipeline

QualiSight AI is a multi-tier, production-ready computer vision and machine learning system for automated image quality assessment, defect classification, and localized explainability.

---

## 🌟 System Architecture

QualiSight AI utilizes a dual-layer hybrid architecture:

```
                          ┌────────────────────────┐
                          │     Uploaded Image     │
                          └───────────┬────────────┘
                                      │
            ┌─────────────────────────┴─────────────────────────┐
            │                                                   │
            ▼                                                   ▼
 ┌──────────────────────┐                           ┌──────────────────────┐
 │       Layer A        │                           │       Layer B        │
 │ Classical Statistics │                           │ Deep Learning CNN    │
 │ (17 Domain Features) │                           │ (MobileNetV2)        │
 └──────────┬───────────┘                           └──────────┬───────────┘
            │ Random Forest                             │ Grad-CAM Heatmap
            │ Laplace Calibration                       │ Defect Logits
            ▼                                                   ▼
            └─────────────────────────┬─────────────────────────┘
                                      │
                                      ▼
                        ┌───────────────────────────┐
                        │   Decision Fusion Engine  │
                        │ 0–100 Fused Quality Score │
                        │  3-Tier Quality Label     │
                        └─────────────┬─────────────┘
                                      │
                                      ▼
                      ┌───────────────────────────────┐
                      │ REST API & React Web Frontend │
                      └───────────────────────────────┘
```

1. **Layer A — Classical Domain-Grounded Statistics**:
   - Computes 17 features: Laplacian variance, Tenengrad gradient, high-frequency energy ratio, Mean/Std/Skew brightness, underexposure/overexposure clipped pixel ratios, Wavelet MAD noise estimate, RMS contrast, HSV color saturation, and DCT $8\times8$ block artifact scoring.
   - Evaluated through a balanced Random Forest classifier with per-instance $z$-score explainability.

2. **Layer B — Deep Learning Defect Detection**:
   - Fine-tuned MobileNetV2 architecture with weighted binary cross-entropy for structural anomalies (scratches, blotches, sensor noise, block artifacts).
   - Generates real-time Grad-CAM localization heatmaps from `features[-1]`.

3. **Layer C — Fused Decision Engine**:
   - Produces a calibrated 0–100 quality score and categorical labels (`ACCEPTABLE`, `DEGRADED`, `DEFECTIVE`).

---

## 🚀 Quickstart & Deployment

### Option 1: Run via Docker Compose (Recommended)

Ensure Docker Desktop is running, then execute from the repository root:

```bash
docker compose build
docker compose up -d
```

- **Web Frontend**: Open [http://localhost:3000](http://localhost:3000)
- **Backend API Docs**: Open [http://localhost:8000/docs](http://localhost:8000/docs)
- **Health Check**: `GET http://localhost:8000/api/health`

### Option 2: Run Locally (Development Mode)

#### 1. Backend Setup:
```bash
cd backend
python -m venv venv
venv\Scripts\activate          # On Linux/macOS: source venv/bin/activate
pip install -r requirements.txt
python -m uvicorn backend.app.main:app --host 0.0.0.0 --port 8000 --reload
```
*Database Setup*: SQLite database file is created automatically on first backend startup at `data/imaging_assessment.db` (or as configured in `DATABASE_URL`) — no manual migration or setup step required.

#### 2. Frontend Setup:
```bash
cd frontend
npm install
npm run dev -- --host 127.0.0.1 --port 5173
```
Open [http://localhost:5173](http://localhost:5173) in your browser.

---

## 📡 API Reference & curl Examples

### 1. Health & Readiness Check
```bash
curl -X GET http://localhost:8000/api/health
```
**Response:**
```json
{
  "status": "healthy",
  "models_loaded": true,
  "details": {
    "classical_model": "loaded",
    "cnn_defect_model": "loaded",
    "device": "cpu",
    "database": "connected"
  }
}
```

### 2. Analyze Image Quality (`POST /api/analyze`)
- **Max file size**: 20MB (documented in `.env.example`)
- **Supported formats**: `image/jpeg`, `image/png`, `image/webp`, `image/bmp`

```bash
curl -X POST http://localhost:8000/api/analyze \
  -F "file=@sample_images/0804_blur_g_med.jpg"
```
**Response:**
```json
{
  "id": "61d21eb2-7e71-4261-8b01-adefd192d54c",
  "filename": "0804_blur_g_med.jpg",
  "quality_score": 47,
  "quality_label": "DEGRADED",
  "issues": [
    {
      "type": "blur",
      "severity": "high",
      "confidence": 0.9901
    }
  ],
  "image_stats": {
    "sharpness": 9.0329,
    "mean_brightness": 136.4149,
    "noise_estimate": 0.0,
    "contrast": 0.2317,
    "saturation_mean": 0.2249
  },
  "explanation": {
    "top_contributing_features": [
      "block_artifact_score",
      "high_freq_ratio",
      "sharpness",
      "tenengrad"
    ],
    "cnn_defect_confidence": 0.1741,
    "gradcam_overlay": "data:image/jpeg;base64,/9j/4AAQSkZJRg..."
  },
  "created_at": "2026-08-27T16:30:07.590210"
}
```

### 3. List Past Analyses (`GET /api/analyses`)
```bash
curl -X GET "http://localhost:8000/api/analyses?page=1&page_size=10"
```

### 4. Retrieve Single Past Analysis (`GET /api/analyses/{id}`)
```bash
curl -X GET "http://localhost:8000/api/analyses/61d21eb2-7e71-4261-8b01-adefd192d54c"
```

---

## 🧪 Automated Testing Suite

Run the full pytest validation suite:
```bash
pytest backend/tests/ -v
```

Run mobile viewport Playwright verification:
```bash
python backend/tests/verify_mobile_375px.py
```

---

## 📊 Evaluation Summary & Performance

- **Overall 3-Tier Classification Accuracy**: **`84.62%`** on 390 held-out test images.
- **Defect Detection ROC-AUC**: **`0.9770`** (MobileNetV2 with Grad-CAM).
- **Quality Score Statistics by Tier**:
  - `ACCEPTABLE`: $77.00 \pm 10.90$ (Min: 45, Max: 91)
  - `DEGRADED`: $46.18 \pm 8.74$ (Min: 20, Max: 89)
  - `DEFECTIVE`: $11.38 \pm 9.61$ (Min: 0, Max: 41)
- **Explainability & Gating Design Decisions (PRD §4, §10)**:
  - **Grad-CAM Overlay Generation**: Grad-CAM heatmaps are generated via backpropagation from the CNN defect logit through the target feature extractor layer (`features[-1]`). An overlay is produced whenever the post-ReLU pooled activations contain positive energy ($\max(\text{cam}) > 0$). If all backpropagated gradients for the defect class are negative/zero after ReLU rectification (e.g. on `0804_blur_m_high.jpg` where $\max(\text{cam}) = 0$), `gradcam_overlay` returns `null` to avoid rendering blank masks.
  - **Unclassified Degradation Safeguard**: If an image is categorized as `DEGRADED` or `DEFECTIVE` due to multi-feature anomaly drift but no single discrete issue detector (e.g. blur, noise, exposure) crosses its $\ge 0.50$ threshold, the fusion pipeline automatically generates an `unclassified` fallback issue entry (`confidence = 1 - score/100`). This ensures the API payload and UI remain internally consistent.
- For complete per-class classification reports, failure case hypotheses, and KADID-10k generalization checks, see [`EVALUATION.md`](file:///d:/All_Projects/AI_Powered_imaging/EVALUATION.md).

---

## 📋 Deviations from Spec (AGENT_RULES §7)

- **Unclassified Degradation Issue Type**: Added `unclassified` as a 7th issue category beyond PRD §6's initial six types to prevent empty `issues[]` lists on non-`ACCEPTABLE` images (justified under PRD §6 clause).
- **Grad-CAM Overlay Explainability**: Produces localized heatmaps whenever backpropagated activation energy is positive ($\max(\text{cam}) > 0$), returning `null` when gradients are completely zeroed after ReLU rectification, rather than rendering empty or blank masks.
- **KADID-10k Generalization Check**: Completed comprehensive metadata and taxonomy evaluation across all 11,085 crowdsourced MOS ratings; full per-image inference was halted per AGENT_RULES §4 fallback protocol due to upstream repository download unavailability.

---

## ⚠️ Known Limitations & Domain Scope

1. **Synthetic Degradation Modeling**: Models are trained on mathematical degradations (wavelet noise, synthetic scratch overlays, Gaussian kernels); extreme real-world camera artifacts (e.g. severe motion skew, optical flare) may require fine-tuning.
2. **Homogeneous Region Sharpness**: Natural clean scenes with extensive flat skies or deep shadows may score in the 60–70 range due to inherently low Laplacian variance.

---

## 📊 Sample Test Images

Sample test images representing distinct quality conditions are located in `sample_images/`:
- **Clean Reference Image**: `sample_images/0804_clean.jpg` (Score: 88, ACCEPTABLE, Defect Conf: 26%)
- **Gaussian Blur**: `sample_images/0804_blur_g_med.jpg` (Score: 47, DEGRADED, Blur detected, Defect Conf: 17%, Grad-CAM heatmap generated)
- **Severe Motion Blur**: `sample_images/0804_blur_m_high.jpg` (Score: 23, DEFECTIVE, Severe blur detected, Defect Conf: 7%, Grad-CAM null due to zero rectified gradient energy)
- **Compound Noise & Scratch Defect**: `sample_images/0804_compound_noise_defect.jpg` (Score: 0, DEFECTIVE, Noise & Defect detected, Defect Conf: 98%, Grad-CAM heatmap generated)

