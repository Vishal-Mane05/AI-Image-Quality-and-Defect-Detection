"""
Synthetic Degradation Pipeline Implementation

Applies controlled synthetic degradations:
- Gaussian and Motion Blur
- Underexposure & Overexposure (Brightness & Gamma adjustments)
- Gaussian, Speckle, and Salt & Pepper Noise
- JPEG Compression & Block Corruption
- Occlusion Artifacts, Color Shifts, and Scratches (Visual Defects)
"""

import io
import cv2
import numpy as np
from PIL import Image
import random
from typing import Tuple, Dict, Any, List

from .degradation_config import (
    BLUR_CONFIG,
    UNDEREXPOSURE_CONFIG,
    OVEREXPOSURE_CONFIG,
    NOISE_CONFIG,
    CORRUPTION_CONFIG,
    DEFECT_CONFIG,
)


def apply_blur(img: np.ndarray, severity: int = 1, blur_type: str = "gaussian") -> np.ndarray:
    """
    severity: 0 (low), 1 (medium), 2 (high)
    """
    severity = max(0, min(2, severity))
    if blur_type == "gaussian":
        ksize = BLUR_CONFIG["gaussian_kernel_sizes"][severity]
        return cv2.GaussianBlur(img, (ksize, ksize), 0)
    elif blur_type == "motion":
        ksize = BLUR_CONFIG["motion_kernel_sizes"][severity]
        angle = random.choice(BLUR_CONFIG["motion_angles"])
        # Generate motion blur kernel
        kernel = np.zeros((ksize, ksize))
        center = ksize // 2
        if angle == 0:
            kernel[center, :] = 1.0
        elif angle == 90:
            kernel[:, center] = 1.0
        elif angle == 45:
            np.fill_diagonal(kernel, 1.0)
        else:
            kernel = np.fliplr(np.diag(np.ones(ksize)))
        kernel = kernel / np.sum(kernel)
        return cv2.filter2D(img, -1, kernel)
    return img


def apply_underexposure(img: np.ndarray, severity: int = 1) -> np.ndarray:
    severity = max(0, min(2, severity))
    factor = UNDEREXPOSURE_CONFIG["brightness_factors"][severity]
    gamma = UNDEREXPOSURE_CONFIG["gamma_values"][severity]
    
    # Scale brightness and apply gamma
    norm = (img.astype(np.float32) / 255.0) * factor
    norm = np.power(norm, gamma)
    res = np.clip(norm * 255.0, 0, 255).astype(np.uint8)
    return res


def apply_overexposure(img: np.ndarray, severity: int = 1) -> np.ndarray:
    severity = max(0, min(2, severity))
    factor = OVEREXPOSURE_CONFIG["brightness_factors"][severity]
    gamma = OVEREXPOSURE_CONFIG["gamma_values"][severity]
    
    norm = (img.astype(np.float32) / 255.0) * factor
    norm = np.power(norm, gamma)
    res = np.clip(norm * 255.0, 0, 255).astype(np.uint8)
    return res


def apply_noise(img: np.ndarray, severity: int = 1, noise_type: str = "gaussian") -> np.ndarray:
    severity = max(0, min(2, severity))
    img_float = img.astype(np.float32)
    
    if noise_type == "gaussian":
        sigma = NOISE_CONFIG["gaussian_sigmas"][severity]
        gauss = np.random.normal(0, sigma, img.shape).astype(np.float32)
        noisy = np.clip(img_float + gauss, 0, 255).astype(np.uint8)
        return noisy
    elif noise_type == "speckle":
        var = NOISE_CONFIG["speckle_variances"][severity]
        speckle = np.random.normal(0, np.sqrt(var), img.shape).astype(np.float32)
        noisy = np.clip(img_float + img_float * speckle, 0, 255).astype(np.uint8)
        return noisy
    elif noise_type == "salt_pepper":
        amount = NOISE_CONFIG["salt_pepper_amounts"][severity]
        out = img.copy()
        # Salt
        num_salt = np.ceil(amount * img.size * 0.5)
        coords = [np.random.randint(0, i - 1, int(num_salt)) for i in img.shape[:2]]
        out[tuple(coords)] = 255
        # Pepper
        num_pepper = np.ceil(amount * img.size * 0.5)
        coords = [np.random.randint(0, i - 1, int(num_pepper)) for i in img.shape[:2]]
        out[tuple(coords)] = 0
        return out
    return img


def apply_corruption(img: np.ndarray, severity: int = 1, corruption_type: str = "jpeg") -> np.ndarray:
    severity = max(0, min(2, severity))
    if corruption_type == "jpeg":
        quality = CORRUPTION_CONFIG["jpeg_qualities"][severity]
        encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
        _, encimg = cv2.imencode('.jpg', img, encode_param)
        decimg = cv2.imdecode(encimg, 1)
        return decimg if decimg is not None else img
    elif corruption_type == "block_drop":
        out = img.copy()
        h, w = img.shape[:2]
        num_blocks = CORRUPTION_CONFIG["block_drop_counts"][severity]
        block_sz = CORRUPTION_CONFIG["block_sizes"][severity]
        for _ in range(num_blocks):
            bx = random.randint(0, max(0, w - block_sz))
            by = random.randint(0, max(0, h - block_sz))
            # Random color noise or black block
            if random.random() > 0.5:
                out[by:by+block_sz, bx:bx+block_sz] = np.random.randint(0, 256, (block_sz, block_sz, 3), dtype=np.uint8)
            else:
                out[by:by+block_sz, bx:bx+block_sz] = 0
        return out
    return img


def apply_defect(img: np.ndarray, severity: int = 1, defect_type: str = "occlusion") -> np.ndarray:
    severity = max(0, min(2, severity))
    out = img.copy()
    h, w = img.shape[:2]
    
    if defect_type == "occlusion":
        num_occ = DEFECT_CONFIG["occlusion_counts"][severity]
        min_sz, max_sz = DEFECT_CONFIG["occlusion_size_range"]
        for _ in range(num_occ):
            sz_w = int(w * random.uniform(min_sz, max_sz) * (severity + 1) * 0.7)
            sz_h = int(h * random.uniform(min_sz, max_sz) * (severity + 1) * 0.7)
            x = random.randint(0, max(0, w - sz_w))
            y = random.randint(0, max(0, h - sz_h))
            # Unnatural solid / pattern patch
            patch_color = random.choice([(255, 0, 128), (0, 255, 255), (0, 0, 0), (255, 255, 255)])
            cv2.rectangle(out, (x, y), (x + sz_w, y + sz_h), patch_color, -1)
    elif defect_type == "channel_shift":
        offset = DEFECT_CONFIG["channel_shift_offsets"][severity]
        b, g, r = cv2.split(out)
        # Shift red channel right, blue channel left
        r = np.roll(r, offset, axis=1)
        b = np.roll(b, -offset, axis=0)
        out = cv2.merge([b, g, r])
    elif defect_type == "scratch":
        num_scratches = DEFECT_CONFIG["scratch_counts"][severity]
        for _ in range(num_scratches):
            pt1 = (random.randint(0, w), random.randint(0, h))
            pt2 = (random.randint(0, w), random.randint(0, h))
            thickness = random.randint(2, 4)
            color = random.choice([(255, 255, 255), (0, 0, 0), (20, 200, 20)])
            cv2.line(out, pt1, pt2, color, thickness)
    return out
