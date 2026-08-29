import pytest
import numpy as np
import cv2

from backend.app.ml.fusion_pipeline import QualityAssessmentPipeline

@pytest.fixture(scope="module")
def pipeline():
    return QualityAssessmentPipeline()

def test_pipeline_acceptable_image(pipeline):
    # Load clean test image
    clean_path = "data/processed/test/0804_clean_center.jpg"
    res = pipeline.analyze_image(clean_path, filename="0804_clean_center.jpg")
    
    assert res["filename"] == "0804_clean_center.jpg"
    assert 0 <= res["quality_score"] <= 100
    assert res["quality_label"] in ["ACCEPTABLE", "DEGRADED", "DEFECTIVE"]
    assert "sharpness" in res["image_stats"]
    assert "mean_brightness" in res["image_stats"]
    assert "noise_estimate" in res["image_stats"]
    assert "contrast" in res["image_stats"]
    assert "saturation_mean" in res["image_stats"]
    assert "top_contributing_features" in res["explanation"]
    assert "cnn_defect_confidence" in res["explanation"]

def test_pipeline_defect_image(pipeline):
    # Load defect test image
    defect_path = "data/processed/test/0804_compound_noise_defect.jpg"
    res = pipeline.analyze_image(defect_path, filename="0804_compound_noise_defect.jpg")
    
    assert res["quality_label"] == "DEFECTIVE"
    assert res["explanation"]["cnn_defect_confidence"] > 0.50
    assert any(iss["type"] == "defect" for iss in res["issues"])
    assert res["explanation"]["gradcam_overlay"] is not None

def test_pipeline_scoring_bounds(pipeline):
    # Check bounds with edge case inputs
    zeros_img = np.zeros((224, 224, 3), dtype=np.uint8)
    res_zeros = pipeline.analyze_image(zeros_img)
    assert 0 <= res_zeros["quality_score"] <= 100
    
    noise_img = np.random.randint(0, 256, (224, 224, 3), dtype=np.uint8)
    res_noise = pipeline.analyze_image(noise_img)
    assert 0 <= res_noise["quality_score"] <= 100
