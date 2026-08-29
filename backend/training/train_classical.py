"""
Classical Model Training Script (Stage 2)

Performs:
1. Feature vector extraction across train, val, and test splits.
2. Trains:
   - Primary multi-class classifier (Random Forest) for `quality_label` (ACCEPTABLE, DEGRADED, DEFECTIVE)
   - Per-issue binary/multi-label classifiers for issue detection & confidence:
     (blur, underexposure, overexposure, noise, corruption)
3. Evaluates with:
   - Precision, Recall, F1 per class and per issue
   - Confusion matrices (printed and saved)
   - Feature importances / explanation weights
4. Saves versioned model artifacts under /models/.
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Any, Tuple
from tqdm import tqdm

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, f1_score, precision_score, recall_score
from backend.app.ml.feature_extraction import extract_all_features, FEATURE_NAMES

MANIFEST_PATH = Path("data/processed/dataset_manifest.json")
FEATURES_CACHE_PATH = Path("data/processed/extracted_features.csv")
MODELS_DIR = Path("models")
STAGE2_METRICS_PATH = Path("models/stage2_classical_metrics.json")


def extract_or_load_dataset_features() -> pd.DataFrame:
    """
    Extracts features for all images in manifest, or loads cached dataframe.
    """
    if FEATURES_CACHE_PATH.exists():
        print(f"Loading cached features from {FEATURES_CACHE_PATH}...")
        return pd.read_csv(FEATURES_CACHE_PATH)
        
    print(f"Loading manifest from {MANIFEST_PATH}...")
    with open(MANIFEST_PATH, "r") as f:
        manifest = json.load(f)
        
    print(f"Extracting features for {len(manifest)} images...")
    rows = []
    for item in tqdm(manifest, desc="Extracting classical features"):
        img_path = item["image_path"]
        try:
            feats = extract_all_features(img_path)
            row = {
                "image_path": img_path,
                "base_image": item["base_image"],
                "split": item["split"],
                "quality_label": item["quality_label"],
                "is_defect": item.get("is_defect", False),
            }
            # Issue ground truths
            issue_types = {iss["type"]: iss.get("severity", "medium") for iss in item.get("issues", [])}
            row["has_blur"] = 1 if "blur" in issue_types else 0
            row["has_underexposure"] = 1 if "underexposure" in issue_types else 0
            row["has_overexposure"] = 1 if "overexposure" in issue_types else 0
            row["has_noise"] = 1 if "noise" in issue_types else 0
            row["has_corruption"] = 1 if "corruption" in issue_types else 0
            row["has_defect"] = 1 if "defect" in issue_types else 0
            
            row.update(feats)
            rows.append(row)
        except Exception as e:
            print(f"Error processing {img_path}: {e}")
            
    df = pd.DataFrame(rows)
    FEATURES_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(FEATURES_CACHE_PATH, index=False)
    print(f"Saved extracted features cache ({len(df)} rows) to {FEATURES_CACHE_PATH}")
    return df


def train_and_evaluate_classical():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    df = extract_or_load_dataset_features()
    
    train_df = df[df["split"] == "train"]
    val_df = df[df["split"] == "val"]
    test_df = df[df["split"] == "test"]
    
    print(f"\nSplit sizes -> Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")
    
    X_train = train_df[FEATURE_NAMES].values
    X_val = val_df[FEATURE_NAMES].values
    X_test = test_df[FEATURE_NAMES].values
    
    # 1. Quality Label Multi-class Classifier
    y_label_train = train_df["quality_label"].values
    y_label_val = val_df["quality_label"].values
    y_label_test = test_df["quality_label"].values
    
    print("\n--- Training Quality Label Classifier (Random Forest) ---")
    label_clf = RandomForestClassifier(
        n_estimators=150,
        max_depth=12,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )
    label_clf.fit(X_train, y_label_train)
    
    val_preds = label_clf.predict(X_val)
    test_preds = label_clf.predict(X_test)
    
    labels_order = ["ACCEPTABLE", "DEGRADED", "DEFECTIVE"]
    print("\n--- TEST SET CLASSIFICATION REPORT (quality_label) ---")
    report_dict = classification_report(y_label_test, test_preds, labels=labels_order, output_dict=True)
    print(classification_report(y_label_test, test_preds, labels=labels_order, digits=4))
    
    cm = confusion_matrix(y_label_test, test_preds, labels=labels_order)
    print("Confusion Matrix (Labels: ACCEPTABLE, DEGRADED, DEFECTIVE):")
    print(cm)
    
    # Feature Importances
    importances = dict(zip(FEATURE_NAMES, [float(np.round(x, 4)) for x in label_clf.feature_importances_]))
    sorted_importances = dict(sorted(importances.items(), key=lambda item: item[1], reverse=True))
    print("\nTop 5 Feature Importances for Quality Label:")
    for k, v in list(sorted_importances.items())[:5]:
        print(f"  - {k}: {v:.4f}")
        
    # 2. Per-Issue Classifiers (blur, underexposure, overexposure, noise, corruption)
    issue_models = {}
    issue_metrics = {}
    issue_columns = [
        ("blur", "has_blur"),
        ("underexposure", "has_underexposure"),
        ("overexposure", "has_overexposure"),
        ("noise", "has_noise"),
        ("corruption", "has_corruption"),
    ]
    
    print("\n--- Training Per-Issue Detectors ---")
    for issue_name, col_name in issue_columns:
        y_iss_train = train_df[col_name].values
        y_iss_test = test_df[col_name].values
        
        iss_clf = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        )
        iss_clf.fit(X_train, y_iss_train)
        iss_preds = iss_clf.predict(X_test)
        
        prec = float(precision_score(y_iss_test, iss_preds, zero_division=0))
        rec = float(recall_score(y_iss_test, iss_preds, zero_division=0))
        f1 = float(f1_score(y_iss_test, iss_preds, zero_division=0))
        
        print(f"Issue: {issue_name:<15} | Prec: {prec:.4f} | Rec: {rec:.4f} | F1: {f1:.4f}")
        
        issue_models[issue_name] = iss_clf
        issue_metrics[issue_name] = {"precision": prec, "recall": rec, "f1": f1}
        
    # 3. Save Model Artifacts
    model_bundle = {
        "label_classifier": label_clf,
        "issue_classifiers": issue_models,
        "feature_names": FEATURE_NAMES,
        "labels_order": labels_order,
        "feature_importances": sorted_importances,
        "version": "v1.0-classical"
    }
    
    bundle_path = MODELS_DIR / "classical_classifier.joblib"
    joblib.dump(model_bundle, bundle_path)
    print(f"\nSaved classical model bundle to {bundle_path}")
    
    metrics_summary = {
        "quality_label_report": report_dict,
        "confusion_matrix": cm.tolist(),
        "labels_order": labels_order,
        "per_issue_metrics": issue_metrics,
        "feature_importances": sorted_importances
    }
    
    with open(STAGE2_METRICS_PATH, "w") as f:
        json.dump(metrics_summary, f, indent=2)
    print(f"Saved Stage 2 metrics summary to {STAGE2_METRICS_PATH}")
    return metrics_summary


if __name__ == "__main__":
    train_and_evaluate_classical()
