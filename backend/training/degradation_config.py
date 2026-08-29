"""
Degradation Configuration Constants

All parameters for synthetic degradation generation are defined here as named constants.
No magic numbers allowed in code.
"""

from typing import Dict, Any, List

# Blur settings
BLUR_CONFIG = {
    "gaussian_kernel_sizes": [7, 15, 25],      # Low, Medium, High blur
    "motion_kernel_sizes": [9, 17, 27],        # Low, Medium, High motion
    "motion_angles": [0, 45, 90, 135]
}

# Underexposure settings (gamma > 1 or brightness scaling < 1)
UNDEREXPOSURE_CONFIG = {
    "brightness_factors": [0.45, 0.30, 0.15],  # Low, Medium, High underexposure
    "gamma_values": [1.8, 2.5, 3.5]
}

# Overexposure settings (gamma < 1 or brightness scaling > 1)
OVEREXPOSURE_CONFIG = {
    "brightness_factors": [1.5, 2.0, 2.8],    # Low, Medium, High overexposure
    "gamma_values": [0.6, 0.4, 0.25]
}

# Noise injection settings
NOISE_CONFIG = {
    "gaussian_sigmas": [15.0, 30.0, 50.0],    # Low, Medium, High Gaussian noise
    "speckle_variances": [0.05, 0.15, 0.30],  # Low, Medium, High Speckle noise
    "salt_pepper_amounts": [0.02, 0.05, 0.10]
}

# Corruption settings (JPEG compression & packet/block loss)
CORRUPTION_CONFIG = {
    "jpeg_qualities": [25, 12, 5],            # Low, Medium, High compression artifact
    "block_drop_counts": [3, 8, 15],          # Random block drop / glitch
    "block_sizes": [16, 32, 64]
}

# Visual Defect settings (Occlusions, unnatural scratch/patch artifacts, color channel shifts)
DEFECT_CONFIG = {
    "occlusion_counts": [1, 2, 4],
    "occlusion_size_range": (0.05, 0.20),     # fraction of image dimension
    "channel_shift_offsets": [15, 30, 60],    # chromatic aberration / shift
    "scratch_counts": [2, 5, 10]
}

# Overall Quality Label Thresholds for Synthesis
# Clean -> ACCEPTABLE
# Low/Medium single distortion -> DEGRADED
# High single distortion or Compound distortions -> DEFECTIVE
LABEL_TAXONOMY = {
    "ACCEPTABLE": "ACCEPTABLE",
    "DEGRADED": "DEGRADED",
    "DEFECTIVE": "DEFECTIVE"
}

# Supported Issue Types
ISSUE_TYPES = [
    "blur",
    "underexposure",
    "overexposure",
    "noise",
    "corruption",
    "defect"
]
