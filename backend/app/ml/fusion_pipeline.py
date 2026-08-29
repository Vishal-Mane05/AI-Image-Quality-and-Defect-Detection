"""
Fusion and Explainability Pipeline per PRD.md Section 4 & 7

Integrates:
- Layer A: Classical Random Forest classifier & statistical issue detectors
- Layer B: MobileNetV2 CNN defect confidence & Grad-CAM visual heatmap
- Fusion Logic: Combines classical class probabilities and CNN defect score into a calibrated [0-100] quality score
- Output Formatter: Conforms exactly to the PRD.md Section 7 API schema
"""

import io
import base64
import cv2
import numpy as np
from PIL import Image
from pathlib import Path
from typing import Dict, Any, List, Union, Optional

from .classical_pipeline import ClassicalPipeline
from .cnn_pipeline import CNNInferencePipeline


class QualityAssessmentPipeline:
    """
    End-to-end Hybrid Image Quality Assessment & Defect Detection Engine.
    """
    def __init__(
        self,
        classical_model_path: Optional[str] = None,
        cnn_weights_path: Optional[str] = None
    ):
        self.classical_pipe = ClassicalPipeline(classical_model_path) if classical_model_path else ClassicalPipeline()
        self.cnn_pipe = CNNInferencePipeline(cnn_weights_path) if cnn_weights_path else CNNInferencePipeline()

    def compute_fused_quality_score(
        self,
        label_probs: Dict[str, float],
        defect_confidence: float,
        detected_issues: List[Dict[str, Any]]
    ) -> int:
        """
        Fused Quality Score Computation Scheme:
        
        1. Base Score from Classical Classifier Probabilities:
           - ACCEPTABLE probability maps to 100 points
           - DEGRADED probability maps to 55 points
           - DEFECTIVE probability maps to 15 points
           base_score = (P(ACCEPTABLE)*100 + P(DEGRADED)*55 + P(DEFECTIVE)*15)
           
        2. CNN Defect Impact:
           - defect_penalty = defect_confidence * 45.0 points
           
        3. Issue Multi-Penalty:
           - Additional reduction based on high-severity detected classical issues:
             high severity: -10 pts, medium: -5 pts, low: -2 pts
             
        Score is clipped to [0, 100].
        """
        p_acc = label_probs.get("ACCEPTABLE", 0.0)
        p_deg = label_probs.get("DEGRADED", 0.0)
        p_def = label_probs.get("DEFECTIVE", 0.0)
        
        # Base classical score (range 15 - 100)
        base_score = (p_acc * 100.0) + (p_deg * 55.0) + (p_def * 15.0)
        
        # Defect penalty from CNN (0 to 45 pts deduction)
        cnn_penalty = defect_confidence * 45.0
        
        # Accumulated issue severity penalty
        issue_penalty = 0.0
        for iss in detected_issues:
            sev = iss.get("severity", "low")
            if sev == "high":
                issue_penalty += 8.0
            elif sev == "medium":
                issue_penalty += 4.0
            else:
                issue_penalty += 1.5
                
        # Combined weighted score
        final_score = base_score - (0.6 * cnn_penalty) - (0.4 * issue_penalty)
        final_score = int(np.clip(np.round(final_score), 0, 100))
        return final_score

    def determine_final_quality_label(
        self,
        quality_score: int,
        classical_label: str,
        defect_confidence: float
    ) -> str:
        """
        Determines final label per PRD.md Section 5a:
        - ACCEPTABLE: quality_score >= 70 and not a strong structural defect
        - DEFECTIVE: quality_score < 35 or defect_confidence >= 0.75
        - DEGRADED: 35 <= quality_score < 70
        """
        if defect_confidence >= 0.75 or quality_score < 35:
            return "DEFECTIVE"
        elif quality_score >= 70 and defect_confidence < 0.50:
            return "ACCEPTABLE"
        else:
            return "DEGRADED"

    def generate_gradcam_overlay_base64(self, original_bgr: np.ndarray, heatmap: Optional[np.ndarray]) -> Optional[str]:
        """
        Overlays Grad-CAM heatmap on top of original image and encodes as JPEG Base64.
        """
        if heatmap is None or np.max(heatmap) == 0:
            return None
        
        h, w = original_bgr.shape[:2]
        heatmap_resized = cv2.resize(heatmap, (w, h))
        heatmap_uint8 = np.uint8(255 * heatmap_resized)
        
        # Apply Jet colormap
        color_map = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
        
        # Alpha blend (60% original, 40% heatmap)
        overlay = cv2.addWeighted(original_bgr, 0.6, color_map, 0.4, 0)
        
        _, buffer = cv2.imencode('.jpg', overlay, [cv2.IMWRITE_JPEG_QUALITY, 85])
        encoded = base64.b64encode(buffer).decode("utf-8")
        return f"data:image/jpeg;base64,{encoded}"

    def analyze_image(self, image_input: Union[str, np.ndarray, bytes], filename: str = "uploaded_image.jpg") -> Dict[str, Any]:
        """
        Full analysis pipeline conforming to PRD.md Section 7 API response format.
        """
        if isinstance(image_input, bytes):
            nparr = np.frombuffer(image_input, np.uint8)
            bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            if bgr is None:
                raise ValueError("Could not decode image bytes. File may be corrupted.")
        elif isinstance(image_input, str):
            bgr = cv2.imread(image_input)
            if bgr is None:
                raise ValueError(f"Could not read image file at {image_input}")
        elif isinstance(image_input, np.ndarray):
            bgr = image_input
        else:
            raise TypeError("Unsupported image input type.")
            
        # 1. Run Layer A (Classical Feature Extraction & RF Classifier)
        classical_res = self.classical_pipe.predict(bgr)
        
        # 2. Run Layer B (CNN Defect Classifier & Grad-CAM)
        cnn_res = self.cnn_pipe.predict(bgr, generate_cam=True)
        
        # Check if CNN detected a visual defect issue
        detected_issues = list(classical_res["detected_issues"])
        if cnn_res["defect_confidence"] >= 0.50:
            defect_sev = "high" if cnn_res["defect_confidence"] > 0.85 else ("medium" if cnn_res["defect_confidence"] > 0.65 else "low")
            detected_issues.append({
                "type": "defect",
                "severity": defect_sev,
                "confidence": cnn_res["defect_confidence"]
            })
            
        # 3. Fuse Scores
        quality_score = self.compute_fused_quality_score(
            label_probs=classical_res["label_probabilities"],
            defect_confidence=cnn_res["defect_confidence"],
            detected_issues=detected_issues
        )
        
        quality_label = self.determine_final_quality_label(
            quality_score=quality_score,
            classical_label=classical_res["quality_label"],
            defect_confidence=cnn_res["defect_confidence"]
        )

        # Safeguard: If quality_label is non-ACCEPTABLE but no discrete classical/CNN issue crossed the 0.50 threshold,
        # populate a fallback unclassified degradation issue to prevent contradictory empty issue lists in responses.
        if quality_label != "ACCEPTABLE" and len(detected_issues) == 0:
            unclass_confidence = float(np.round(1.0 - (quality_score / 100.0), 4))
            unclass_severity = "high" if quality_score < 35 else ("medium" if quality_score < 55 else "low")
            detected_issues.append({
                "type": "unclassified",
                "severity": unclass_severity,
                "confidence": unclass_confidence
            })
        
        # 4. Generate Explainability Artifacts
        gradcam_b64 = self.generate_gradcam_overlay_base64(bgr, cnn_res["gradcam_heatmap"])
        
        # Return PRD Section 7 compliant structured payload
        return {
            "filename": filename,
            "quality_score": quality_score,
            "quality_label": quality_label,
            "issues": detected_issues,
            "image_stats": {
                "sharpness": classical_res["image_stats"]["sharpness"],
                "mean_brightness": classical_res["image_stats"]["mean_brightness"],
                "noise_estimate": classical_res["image_stats"]["noise_estimate"],
                "contrast": classical_res["image_stats"]["contrast"],
                "saturation_mean": classical_res["image_stats"]["saturation_mean"]
            },
            "explanation": {
                "top_contributing_features": classical_res["top_contributing_features"],
                "cnn_defect_confidence": cnn_res["defect_confidence"],
                "gradcam_overlay": gradcam_b64
            }
        }
