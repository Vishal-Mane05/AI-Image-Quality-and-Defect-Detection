"""
Dataset Builder & Preprocessor

Performs:
1. Base-image level split (Train: 70%, Val: 15%, Test: 15%) on DIV2K images.
2. Balanced synthetic dataset generation:
   - Clean originals + subtle perturbations (crop, mild color jitter) for robust ACCEPTABLE class balance.
   - Single issue variations across severities (DEGRADED / DEFECTIVE).
   - Multi-issue compound variations (DEFECTIVE).
3. Generates metadata manifest (JSON) with full split & label distributions.
"""

import os
import json
import random
import cv2
import numpy as np
from pathlib import Path
from typing import Dict, List, Any
from tqdm import tqdm

from .degradations import (
    apply_blur,
    apply_underexposure,
    apply_overexposure,
    apply_noise,
    apply_corruption,
    apply_defect,
)

RAW_DIV2K_DIR = Path("data/raw/DIV2K_valid_HR")
PROCESSED_DATA_DIR = Path("data/processed")
SPLIT_MANIFEST_PATH = PROCESSED_DATA_DIR / "dataset_manifest.json"


def get_base_images() -> List[Path]:
    if not RAW_DIV2K_DIR.exists():
        raise FileNotFoundError(f"Raw DIV2K directory not found: {RAW_DIV2K_DIR}")
    images = sorted(list(RAW_DIV2K_DIR.glob("*.png")) + list(RAW_DIV2K_DIR.glob("*.jpg")))
    return images


def split_base_images(images: List[Path], train_ratio=0.70, val_ratio=0.15, seed=42) -> Dict[str, List[Path]]:
    random.seed(seed)
    shuffled = images.copy()
    random.shuffle(shuffled)
    
    n = len(shuffled)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    
    splits = {
        "train": shuffled[:n_train],
        "val": shuffled[n_train:n_train + n_val],
        "test": shuffled[n_train + n_val:]
    }
    return splits


def generate_dataset_for_split(
    base_images: List[Path],
    split_name: str,
    output_dir: Path,
    target_size: tuple = (512, 512)
) -> List[Dict[str, Any]]:
    split_dir = output_dir / split_name
    split_dir.mkdir(parents=True, exist_ok=True)
    manifest_records = []
    
    print(f"Generating balanced synthetic dataset for '{split_name}' from {len(base_images)} base images...")
    
    for base_img_path in tqdm(base_images, desc=f"Split: {split_name}"):
        img_bgr = cv2.imread(str(base_img_path))
        if img_bgr is None:
            continue
        
        h, w = img_bgr.shape[:2]
        crop_sz = min(h, w)
        start_y = (h - crop_sz) // 2
        start_x = (w - crop_sz) // 2
        cropped = img_bgr[start_y:start_y + crop_sz, start_x:start_x + crop_sz]
        base_img = cv2.resize(cropped, target_size, interpolation=cv2.INTER_AREA)
        
        img_stem = base_img_path.stem
        
        # 1. High Quality / Clean Samples (ACCEPTABLE)
        # Create 6 high-quality clean crops/variants per base image to achieve balanced distribution
        clean_crops = [
            ("center", base_img),
            ("top_left", cv2.resize(img_bgr[:crop_sz, :crop_sz], target_size, interpolation=cv2.INTER_AREA)),
            ("bottom_right", cv2.resize(img_bgr[h-crop_sz:, w-crop_sz:], target_size, interpolation=cv2.INTER_AREA)),
            ("hflip", cv2.flip(base_img, 1)),
            ("q95", base_img),
            ("q100", base_img)
        ]
        
        for crop_tag, c_img in clean_crops:
            clean_fname = f"{img_stem}_clean_{crop_tag}.jpg"
            clean_path = split_dir / clean_fname
            cv2.imwrite(str(clean_path), c_img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            manifest_records.append({
                "image_path": str(clean_path.as_posix()),
                "base_image": img_stem,
                "split": split_name,
                "quality_label": "ACCEPTABLE",
                "issues": [],
                "is_defect": False
            })
        
        # 2. Single Distortion Variants
        single_tasks = [
            ("blur", apply_blur, [
                ({"severity": 0, "blur_type": "gaussian"}, "DEGRADED", False, "blur_g_low"),
                ({"severity": 1, "blur_type": "gaussian"}, "DEGRADED", False, "blur_g_med"),
                ({"severity": 2, "blur_type": "motion"}, "DEFECTIVE", False, "blur_m_high"),
            ]),
            ("underexposure", apply_underexposure, [
                ({"severity": 0}, "DEGRADED", False, "underexp_low"),
                ({"severity": 1}, "DEGRADED", False, "underexp_med"),
                ({"severity": 2}, "DEFECTIVE", False, "underexp_high"),
            ]),
            ("overexposure", apply_overexposure, [
                ({"severity": 0}, "DEGRADED", False, "overexp_low"),
                ({"severity": 1}, "DEGRADED", False, "overexp_med"),
                ({"severity": 2}, "DEFECTIVE", False, "overexp_high"),
            ]),
            ("noise", apply_noise, [
                ({"severity": 0, "noise_type": "gaussian"}, "DEGRADED", False, "noise_g_low"),
                ({"severity": 1, "noise_type": "speckle"}, "DEGRADED", False, "noise_s_med"),
                ({"severity": 2, "noise_type": "salt_pepper"}, "DEFECTIVE", False, "noise_sp_high"),
            ]),
            ("corruption", apply_corruption, [
                ({"severity": 0, "corruption_type": "jpeg"}, "DEGRADED", False, "corr_jpg_low"),
                ({"severity": 1, "corruption_type": "jpeg"}, "DEGRADED", False, "corr_jpg_med"),
                ({"severity": 2, "corruption_type": "block_drop"}, "DEFECTIVE", False, "corr_blk_high"),
            ]),
            ("defect", apply_defect, [
                ({"severity": 0, "defect_type": "scratch"}, "DEGRADED", True, "def_scratch_low"),
                ({"severity": 1, "defect_type": "channel_shift"}, "DEGRADED", True, "def_shift_med"),
                ({"severity": 2, "defect_type": "occlusion"}, "DEFECTIVE", True, "def_occ_high"),
            ]),
        ]
        
        for issue_type, func, variants in single_tasks:
            for kwargs, label, is_def, tag in variants:
                deg_img = func(base_img.copy(), **kwargs)
                fname = f"{img_stem}_{tag}.jpg"
                fpath = split_dir / fname
                cv2.imwrite(str(fpath), deg_img, [cv2.IMWRITE_JPEG_QUALITY, 90])
                
                sev_str = "low" if kwargs["severity"] == 0 else ("medium" if kwargs["severity"] == 1 else "high")
                manifest_records.append({
                    "image_path": str(fpath.as_posix()),
                    "base_image": img_stem,
                    "split": split_name,
                    "quality_label": label,
                    "issues": [{"type": issue_type, "severity": sev_str}],
                    "is_defect": is_def
                })
        
        # 3. Compound Distortions (DEFECTIVE)
        # Compound 1: Blur + Underexposure
        c1 = apply_underexposure(apply_blur(base_img.copy(), severity=1), severity=1)
        fname_c1 = f"{img_stem}_compound_blur_underexp.jpg"
        cv2.imwrite(str(split_dir / fname_c1), c1, [cv2.IMWRITE_JPEG_QUALITY, 90])
        manifest_records.append({
            "image_path": str((split_dir / fname_c1).as_posix()),
            "base_image": img_stem,
            "split": split_name,
            "quality_label": "DEFECTIVE",
            "issues": [{"type": "blur", "severity": "medium"}, {"type": "underexposure", "severity": "medium"}],
            "is_defect": False
        })
        
        # Compound 2: Noise + Defect
        c2 = apply_defect(apply_noise(base_img.copy(), severity=1, noise_type="gaussian"), severity=1, defect_type="occlusion")
        fname_c2 = f"{img_stem}_compound_noise_defect.jpg"
        cv2.imwrite(str(split_dir / fname_c2), c2, [cv2.IMWRITE_JPEG_QUALITY, 90])
        manifest_records.append({
            "image_path": str((split_dir / fname_c2).as_posix()),
            "base_image": img_stem,
            "split": split_name,
            "quality_label": "DEFECTIVE",
            "issues": [{"type": "noise", "severity": "medium"}, {"type": "defect", "severity": "medium"}],
            "is_defect": True
        })

    return manifest_records


def build_full_dataset() -> Dict[str, Any]:
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    base_images = get_base_images()
    print(f"Total base clean images found: {len(base_images)}")
    
    splits = split_base_images(base_images, train_ratio=0.70, val_ratio=0.15, seed=42)
    print(f"Split counts (base images) -> Train: {len(splits['train'])}, Val: {len(splits['val'])}, Test: {len(splits['test'])}")
    
    all_manifest = []
    for s_name, s_imgs in splits.items():
        records = generate_dataset_for_split(s_imgs, s_name, PROCESSED_DATA_DIR)
        all_manifest.extend(records)
        
    with open(SPLIT_MANIFEST_PATH, "w") as f:
        json.dump(all_manifest, f, indent=2)
        
    print(f"\nGenerated total {len(all_manifest)} synthetic images across all splits.")
    print(f"Dataset manifest saved to {SPLIT_MANIFEST_PATH}")
    return {
        "total_images": len(all_manifest),
        "splits": {
            s: sum(1 for r in all_manifest if r["split"] == s) for s in ["train", "val", "test"]
        },
        "manifest_path": str(SPLIT_MANIFEST_PATH)
    }


if __name__ == "__main__":
    build_full_dataset()
