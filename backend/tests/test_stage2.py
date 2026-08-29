import pytest
import numpy as np
import cv2
from pathlib import Path

from backend.app.ml.feature_extraction import extract_all_features, FEATURE_NAMES

def test_feature_extraction_shape_and_keys():
    # Synthetic test image
    img = np.random.randint(0, 256, (128, 128, 3), dtype=np.uint8)
    feats = extract_all_features(img)
    
    assert isinstance(feats, dict)
    for fname in FEATURE_NAMES:
        assert fname in feats, f"Missing feature: {fname}"
        assert isinstance(feats[fname], (float, int))
        assert not np.isnan(feats[fname])

def test_feature_extraction_sharpness_difference():
    # Blurred image should have much lower sharpness than sharp noise
    sharp_img = np.random.randint(0, 256, (128, 128, 3), dtype=np.uint8)
    blurred_img = cv2.GaussianBlur(sharp_img, (21, 21), 0)
    
    sharp_feats = extract_all_features(sharp_img)
    blurred_feats = extract_all_features(blurred_img)
    
    assert blurred_feats["sharpness"] < sharp_feats["sharpness"]
