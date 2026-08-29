import pytest
import os
import json
from pathlib import Path

def test_config_constants():
    from backend.training.degradation_config import (
        BLUR_CONFIG, UNDEREXPOSURE_CONFIG, OVEREXPOSURE_CONFIG,
        NOISE_CONFIG, CORRUPTION_CONFIG, DEFECT_CONFIG
    )
    assert len(BLUR_CONFIG["gaussian_kernel_sizes"]) == 3
    assert len(UNDEREXPOSURE_CONFIG["brightness_factors"]) == 3
    assert len(OVEREXPOSURE_CONFIG["brightness_factors"]) == 3
    assert len(NOISE_CONFIG["gaussian_sigmas"]) == 3
    assert len(CORRUPTION_CONFIG["jpeg_qualities"]) == 3
    assert len(DEFECT_CONFIG["occlusion_counts"]) == 3

def test_kadid_mos_mapping():
    from backend.training.kadid_mapping import map_mos_to_quality_label
    assert map_mos_to_quality_label(4.5) == "ACCEPTABLE"
    assert map_mos_to_quality_label(4.0) == "ACCEPTABLE"
    assert map_mos_to_quality_label(3.5) == "DEGRADED"
    assert map_mos_to_quality_label(2.5) == "DEGRADED"
    assert map_mos_to_quality_label(2.4) == "DEFECTIVE"
    assert map_mos_to_quality_label(1.0) == "DEFECTIVE"
