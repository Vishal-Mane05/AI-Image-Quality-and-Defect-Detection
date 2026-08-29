"""
KADID-10k Generalization Dataset Acquisition and Mapping

Downloads reference images from KADID-10k metadata for cross-dataset generalization check,
and applies the exact taxonomy mapping specified in PRD.md Section 5a.
"""

import os
import random
import pandas as pd
import requests
from pathlib import Path
from typing import Dict, List, Any

KADID_CSV_URL = "http://database.mmsp-kn.de/kadid10k.csv"
KADID_DIR = Path("data/raw/kadid10k")
KADID_CSV_PATH = KADID_DIR / "kadid10k.csv"
KADID_SAMPLES_DIR = Path("data/processed/kadid_eval_sample")

# PRD Section 5a Distortion Mapping:
# KADID distortion type(s) -> Our category (Strict Catch-All per PRD §5a & AGENT_RULES §4)
KADID_TYPE_MAP = {
    # Blur (01-03)
    "gaussian_blur": "blur",
    "lens_blur": "blur",
    "motion_blur": "blur",
    
    # Exposure (16-17)
    "brighten": "overexposure",
    "darken": "underexposure",
    
    # Noise (11, 13-15)
    "white_noise": "noise",
    "impulse_noise": "noise",
    "multiplicative_noise": "noise",
    "denoise": "noise",
    
    # Corruption (06, 09, 10)
    "color_quantization": "corruption",
    "jpeg_compression": "corruption",
    "jpeg2000_compression": "corruption",
    
    # Defect (04, 05, 07, 08, 12, 18, 19, 20, 21, 22, 23, 24, 25 - Catch-All)
    "color_diffusion": "defect",
    "color_shift": "defect",
    "color_saturation_1": "defect",
    "color_saturation_2": "defect",
    "white_noise_in_color_component": "defect",
    "mean_shift": "defect",
    "jitter": "defect",
    "non_eccentricity_patch": "defect",
    "pixelate": "defect",
    "quantization": "defect",
    "color_block": "defect",
    "high_sharpen": "defect",
    "contrast_change": "defect"
}


def map_mos_to_quality_label(mos: float) -> str:
    """
    MOS (1-5) -> quality_label mapping per PRD Section 5a:
    - MOS >= 4.0 -> ACCEPTABLE
    - 2.5 <= MOS < 4.0 -> DEGRADED
    - MOS < 2.5 -> DEFECTIVE
    """
    if mos >= 4.0:
        return "ACCEPTABLE"
    elif mos >= 2.5:
        return "DEGRADED"
    else:
        return "DEFECTIVE"
