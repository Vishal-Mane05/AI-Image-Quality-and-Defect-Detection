"""
Classical Quality & Issue Predictor Module

Loads the trained Random Forest models and extracts statistical features
for inference on arbitrary uploaded images with instance-level feature explainability.
"""

import os
import joblib
import numpy as np
from pathlib import Path
from typing import Dict, Any, List, Union

from .feature_extraction import extract_all_features, FEATURE_NAMES

MODEL_PATH = Path("models/classical_classifier.joblib")

# Pristine/Clean reference distribution (computed from 600 clean DIV2K images)
# Used for instance-level feature deviation scoring: z_score * global_feature_importance
REFERENCE_FEATURE_STATS = {
    "sharpness": {"mean": 1910.71, "std": 1860.05},
    "tenengrad": {"mean": 18166.29, "std": 11821.98},
    "mean_brightness": {"mean": 110.54, "std": 34.28},
    "median_brightness": {"mean": 107.27, "std": 44.09},
    "brightness_std": {"mean": 55.77, "std": 13.29},
    "brightness_skew": {"mean": 0.28, "std": 0.81},
    "underexp_clipped_ratio": {"mean": 0.0198, "std": 0.056},
    "overexp_clipped_ratio": {"mean": 0.0101, "std": 0.029},
    "noise_estimate": {"mean": 0.0115, "std": 0.009},
    "noise_sigma": {"mean": 2.92, "std": 2.29},
    "flat_region_var": {"mean": 2838.68, "std": 2155.37},
    "contrast": {"mean": 0.2187, "std": 0.052},
    "histogram_spread": {"mean": 0.682, "std": 0.145},
    "saturation_mean": {"mean": 0.342, "std": 0.161},
    "saturation_var": {"mean": 0.0464, "std": 0.027},
    "block_artifact_score": {"mean": 1.014, "std": 0.028},
    "high_freq_ratio": {"mean": 0.416, "std": 0.070}
}


class ClassicalPipeline:
    def __init__(self, model_path: Union[str, Path] = MODEL_PATH):
        self.model_path = Path(model_path)
        self.bundle = None
        self.label_clf = None
        self.issue_clfs = {}
        self.feature_names = FEATURE_NAMES
        self.labels_order = ["ACCEPTABLE", "DEGRADED", "DEFECTIVE"]
        self.load_model()

    def load_model(self):
        if not self.model_path.exists():
            raise FileNotFoundError(f"Classical model artifact not found at {self.model_path}")
        self.bundle = joblib.load(self.model_path)
        self.label_clf = self.bundle["label_classifier"]
        self.issue_clfs = self.bundle["issue_classifiers"]
        self.feature_names = self.bundle.get("feature_names", FEATURE_NAMES)
        self.labels_order = self.bundle.get("labels_order", self.labels_order)

    def compute_instance_level_contributions(self, stats_dict: Dict[str, float]) -> List[str]:
        """
        Computes per-instance feature importance:
        Ranks features by |Z-score from pristine baseline| * Global Model Feature Importance.
        This surfaces what is actually anomalous for THIS specific image (e.g. noise_estimate on noisy images,
        sharpness on blurry images, clipped ratios on exposure images).
        """
        global_importances = self.bundle.get("feature_importances", {})
        instance_scores = {}
        
        for feat_name, val in stats_dict.items():
            if feat_name in REFERENCE_FEATURE_STATS:
                ref = REFERENCE_FEATURE_STATS[feat_name]
                z_score = abs(val - ref["mean"]) / max(1e-5, ref["std"])
                importance = global_importances.get(feat_name, 0.05)
                # Combined per-instance anomaly contribution
                instance_scores[feat_name] = float(z_score * importance)
                
        sorted_feats = sorted(instance_scores.items(), key=lambda x: x[1], reverse=True)
        return [f[0] for f in sorted_feats[:4]]

    def predict(self, image_input: Union[str, np.ndarray]) -> Dict[str, Any]:
        """
        Runs feature extraction and classical classification.
        Returns:
            - quality_label: 'ACCEPTABLE', 'DEGRADED', or 'DEFECTIVE'
            - quality_confidence: probability of the predicted class
            - label_probabilities: dict of class -> float
            - detected_issues: list of {type, severity, confidence}
            - image_stats: raw feature dictionary
            - top_contributing_features: list of instance-level feature names driving decisions
        """
        # 1. Feature Extraction
        stats_dict = extract_all_features(image_input)
        feat_vector = np.array([[stats_dict[fn] for fn in self.feature_names]], dtype=np.float32)
        
        # 2. Quality Label Prediction
        label_probs = self.label_clf.predict_proba(feat_vector)[0]
        prob_dict = {cls_name: float(p) for cls_name, p in zip(self.label_clf.classes_, label_probs)}
        pred_idx = int(np.argmax(label_probs))
        pred_label = self.label_clf.classes_[pred_idx]
        pred_conf = float(label_probs[pred_idx])
        
        # 3. Issue Detections & Calibrated Soft Confidence
        detected_issues = []
        for issue_name, clf in self.issue_clfs.items():
            issue_probs = clf.predict_proba(feat_vector)[0]
            raw_prob = float(issue_probs[1]) if len(issue_probs) > 1 else float(issue_probs[0])
            
            # Smooth uncalibrated tree saturation (Laplace-style smoothing to keep confidence in [0.01, 0.99])
            # RF with 100 trees can output 100/100 = 1.0; smoothing reflects true tree uncertainty
            n_trees = len(clf.estimators_)
            pos_votes = raw_prob * n_trees
            smooth_prob = float((pos_votes + 1.0) / (n_trees + 2.0))
            
            if raw_prob >= 0.50:
                if raw_prob > 0.85:
                    severity = "high"
                elif raw_prob > 0.65:
                    severity = "medium"
                else:
                    severity = "low"
                    
                detected_issues.append({
                    "type": issue_name,
                    "severity": severity,
                    "confidence": float(np.round(smooth_prob, 4))
                })
                
        # 4. Instance-level Top Contributing Features
        top_features = self.compute_instance_level_contributions(stats_dict)
        
        return {
            "quality_label": pred_label,
            "quality_confidence": float(np.round(pred_conf, 4)),
            "label_probabilities": prob_dict,
            "detected_issues": detected_issues,
            "image_stats": stats_dict,
            "top_contributing_features": top_features
        }
