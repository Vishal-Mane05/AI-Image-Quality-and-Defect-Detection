"""
Classical Feature Extraction Pipeline per PRD.md Section 4

Computes interpretable statistical image features:
1. Sharpness: Variance of Laplacian, Tenengrad gradient energy
2. Exposure: Mean & median brightness, histogram skewness, overexposed & underexposed clipped pixel ratio
3. Noise: Wavelet-based noise sigma estimate (MAD of HH subband), local variance in flat regions
4. Contrast: RMS contrast, histogram percentile spread (P95 - P05)
5. Saturation: Mean and variance in HSV Saturation channel
6. Corruption Indicators: DCT blockiness / JPEG grid boundary artifact score, high-frequency energy ratio
"""

import cv2
import numpy as np
import pywt
from scipy import stats
from typing import Dict, Any, List, Union


def compute_sharpness_features(gray: np.ndarray) -> Dict[str, float]:
    """
    Computes Laplacian variance and gradient energy for blur/sharpness detection.
    """
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    lap_var = float(lap.var())
    
    # Sobel gradients
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    grad_mag = np.sqrt(gx**2 + gy**2)
    tenengrad = float(np.mean(grad_mag**2))
    
    return {
        "sharpness": float(np.round(lap_var, 4)),
        "tenengrad": float(np.round(tenengrad, 4))
    }


def compute_exposure_features(gray: np.ndarray) -> Dict[str, float]:
    """
    Computes brightness statistics, skewness, and clipped pixel ratios.
    """
    mean_b = float(np.mean(gray))
    median_b = float(np.median(gray))
    std_b = float(np.std(gray))
    
    # Skewness
    skew_b = float(stats.skew(gray.ravel()))
    
    # Clipped pixel ratios (underexposed <= 5, overexposed >= 250)
    total_pixels = float(gray.size)
    underexp_clipped = float(np.sum(gray <= 5) / total_pixels)
    overexp_clipped = float(np.sum(gray >= 250) / total_pixels)
    
    return {
        "mean_brightness": float(np.round(mean_b, 4)),
        "median_brightness": float(np.round(median_b, 4)),
        "brightness_std": float(np.round(std_b, 4)),
        "brightness_skew": float(np.round(skew_b, 4)),
        "underexp_clipped_ratio": float(np.round(underexp_clipped, 4)),
        "overexp_clipped_ratio": float(np.round(overexp_clipped, 4))
    }


def compute_noise_features(gray: np.ndarray) -> Dict[str, float]:
    """
    Wavelet-based noise estimate using Median Absolute Deviation (MAD) of diagonal HH subband.
    Also computes local variance in low-gradient (flat) regions.
    """
    # 1. Wavelet Donoho-Johnstone Noise Estimator (2D DWT with db1)
    coeffs = pywt.dwt2(gray, 'db1')
    _, (_, _, c_hh) = coeffs
    # sigma = median(|HH|) / 0.6745
    mad = np.median(np.abs(c_hh - np.median(c_hh)))
    wavelet_noise_sigma = float(mad / 0.6745)
    
    # 2. Local variance in flat regions (regions with small Laplacian magnitude)
    lap = np.abs(cv2.Laplacian(gray, cv2.CV_64F))
    flat_mask = lap < np.percentile(lap, 25)
    flat_pixels = gray[flat_mask]
    flat_local_var = float(np.var(flat_pixels)) if len(flat_pixels) > 0 else 0.0
    
    return {
        "noise_estimate": float(np.round(wavelet_noise_sigma / 255.0, 6)),
        "noise_sigma": float(np.round(wavelet_noise_sigma, 4)),
        "flat_region_var": float(np.round(flat_local_var, 4))
    }


def compute_contrast_features(gray: np.ndarray) -> Dict[str, float]:
    """
    RMS contrast and histogram dynamic range (percentile spread).
    """
    # RMS contrast = std(normalized_intensity)
    rms_contrast = float(np.std(gray.astype(np.float32) / 255.0))
    p95 = float(np.percentile(gray, 95))
    p05 = float(np.percentile(gray, 5))
    spread = float((p95 - p05) / 255.0)
    
    return {
        "contrast": float(np.round(rms_contrast, 4)),
        "histogram_spread": float(np.round(spread, 4))
    }


def compute_saturation_features(bgr: np.ndarray) -> Dict[str, float]:
    """
    Mean and variance in HSV Saturation channel.
    """
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    s_channel = hsv[:, :, 1].astype(np.float32) / 255.0
    sat_mean = float(np.mean(s_channel))
    sat_var = float(np.var(s_channel))
    
    return {
        "saturation_mean": float(np.round(sat_mean, 4)),
        "saturation_var": float(np.round(sat_var, 4))
    }


def compute_corruption_features(gray: np.ndarray) -> Dict[str, float]:
    """
    DCT-based block artifact score (detects 8x8 grid JPEG compression artifacts)
    and high-frequency spectral energy.
    """
    h, w = gray.shape
    # Crop to multiple of 8
    h_trim = h - (h % 8)
    w_trim = w - (w % 8)
    if h_trim < 16 or w_trim < 16:
        return {"block_artifact_score": 0.0, "high_freq_ratio": 0.0}
    
    trimmed = gray[:h_trim, :w_trim].astype(np.float32)
    
    # Measure boundary difference vs internal difference across 8x8 grid
    # Horizontal grid boundaries (rows 7, 15, 23...) vs non-boundaries
    diff_h = np.abs(trimmed[1:, :] - trimmed[:-1, :])
    boundary_mask_h = np.zeros_like(diff_h, dtype=bool)
    boundary_mask_h[7::8, :] = True
    
    mean_boundary_h = np.mean(diff_h[boundary_mask_h]) if np.any(boundary_mask_h) else 1e-5
    mean_internal_h = np.mean(diff_h[~boundary_mask_h]) if np.any(~boundary_mask_h) else 1e-5
    blockiness_h = mean_boundary_h / (mean_internal_h + 1e-5)
    
    # Vertical grid boundaries
    diff_w = np.abs(trimmed[:, 1:] - trimmed[:, :-1])
    boundary_mask_w = np.zeros_like(diff_w, dtype=bool)
    boundary_mask_w[:, 7::8] = True
    
    mean_boundary_w = np.mean(diff_w[boundary_mask_w]) if np.any(boundary_mask_w) else 1e-5
    mean_internal_w = np.mean(diff_w[~boundary_mask_w]) if np.any(~boundary_mask_w) else 1e-5
    blockiness_w = mean_boundary_w / (mean_internal_w + 1e-5)
    
    block_artifact_score = float((blockiness_h + blockiness_w) / 2.0)
    
    # High frequency energy in frequency domain via FFT
    f = np.fft.fft2(gray.astype(np.float32))
    fshift = np.fft.fftshift(f)
    mag_spec = np.abs(fshift)
    
    cy, cx = h // 2, w // 2
    r = min(h, w) // 4
    y, x = np.ogrid[:h, :w]
    mask_high = ((y - cy)**2 + (x - cx)**2) > r**2
    
    total_energy = np.sum(mag_spec) + 1e-5
    high_energy = np.sum(mag_spec[mask_high])
    high_freq_ratio = float(high_energy / total_energy)
    
    return {
        "block_artifact_score": float(np.round(block_artifact_score, 4)),
        "high_freq_ratio": float(np.round(high_freq_ratio, 4))
    }


def extract_all_features(image_input: Union[str, np.ndarray]) -> Dict[str, float]:
    """
    Extracts the full statistical feature vector from an image (file path or BGR ndarray).
    Returns dictionary with all PRD Section 4 required features and standard image stats.
    """
    if isinstance(image_input, str):
        bgr = cv2.imread(image_input)
        if bgr is None:
            raise ValueError(f"Unable to read image at path: {image_input}")
    elif isinstance(image_input, np.ndarray):
        bgr = image_input
    else:
        raise TypeError("image_input must be file path string or numpy BGR array")
        
    if len(bgr.shape) == 2:
        gray = bgr
        bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    else:
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        
    features: Dict[str, float] = {}
    features.update(compute_sharpness_features(gray))
    features.update(compute_exposure_features(gray))
    features.update(compute_noise_features(gray))
    features.update(compute_contrast_features(gray))
    features.update(compute_saturation_features(bgr))
    features.update(compute_corruption_features(gray))
    
    return features


FEATURE_NAMES = [
    "sharpness",
    "tenengrad",
    "mean_brightness",
    "median_brightness",
    "brightness_std",
    "brightness_skew",
    "underexp_clipped_ratio",
    "overexp_clipped_ratio",
    "noise_estimate",
    "noise_sigma",
    "flat_region_var",
    "contrast",
    "histogram_spread",
    "saturation_mean",
    "saturation_var",
    "block_artifact_score",
    "high_freq_ratio"
]
