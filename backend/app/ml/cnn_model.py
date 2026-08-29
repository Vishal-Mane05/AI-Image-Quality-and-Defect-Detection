"""
Lightweight CNN Defect Model Architecture (MobileNetV2 backbone) per PRD.md Section 4 Layer B
"""

import torch
import torch.nn as nn
from torchvision import models
from typing import Optional


class DefectCNN(nn.Module):
    """
    Lightweight fine-tuned MobileNetV2 for visual defect classification.
    Outputs a single logit representing defect probability (anomalous occlusions, scratches, channel shifts).
    """
    def __init__(self, pretrained: bool = True, dropout_rate: float = 0.3):
        super().__init__()
        weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
        self.backbone = models.mobilenet_v2(weights=weights)
        
        # Freeze initial feature extraction layers for rapid convergence and efficiency
        for param in self.backbone.features[:12].parameters():
            param.requires_grad = False
            
        in_features = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(in_features, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate),
            nn.Linear(128, 1)  # Binary logit (defect vs normal)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def get_cam_target_layer(self):
        """
        Returns the last convolutional layer in MobileNetV2 features for Grad-CAM explainability.
        """
        return self.backbone.features[-1]
