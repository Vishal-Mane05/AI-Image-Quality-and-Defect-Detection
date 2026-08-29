"""
CNN Defect Inference Pipeline with Grad-CAM Explainability (PRD.md Section 4 Layer B)
"""

import cv2
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
from torchvision import transforms
from pathlib import Path
from typing import Dict, Any, Tuple, Union, Optional

from .cnn_model import DefectCNN

WEIGHTS_PATH = Path("models/defect_mobilenetv2.pth")


class CNNInferencePipeline:
    def __init__(self, weights_path: Union[str, Path] = WEIGHTS_PATH):
        self.weights_path = Path(weights_path)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        self.gradients = None
        self.activations = None
        self.load_model()

    def load_model(self):
        if not self.weights_path.exists():
            raise FileNotFoundError(f"CNN weights artifact not found at {self.weights_path}")
        self.model = DefectCNN(pretrained=False)
        self.model.load_state_dict(torch.load(self.weights_path, map_location=self.device, weights_only=True))
        self.model.to(self.device)
        self.model.eval()
        self._register_hooks()

    def _register_hooks(self):
        target_layer = self.model.get_cam_target_layer()
        
        def forward_hook(module, input, output):
            self.activations = output.detach()
            
        def backward_hook(module, grad_in, grad_out):
            self.gradients = grad_out[0].detach()
            
        target_layer.register_forward_hook(forward_hook)
        target_layer.register_full_backward_hook(backward_hook)

    def predict(self, image_input: Union[str, np.ndarray, Image.Image], generate_cam: bool = True) -> Dict[str, Any]:
        """
        Runs CNN inference on input image.
        Returns:
            - defect_confidence: float [0, 1]
            - is_defect: bool
            - gradcam_heatmap: 2D numpy array [0, 1] or None
        """
        if isinstance(image_input, str):
            pil_img = Image.open(image_input).convert("RGB")
        elif isinstance(image_input, np.ndarray):
            if len(image_input.shape) == 2:
                rgb = cv2.cvtColor(image_input, cv2.COLOR_GRAY2RGB)
            else:
                rgb = cv2.cvtColor(image_input, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb)
        elif isinstance(image_img, Image.Image):
            pil_img = image_input.convert("RGB")
        else:
            raise TypeError("image_input must be path string, numpy array, or PIL Image")
            
        tensor = self.transform(pil_img).unsqueeze(0).to(self.device)
        tensor.requires_grad_(True)
        
        output = self.model(tensor)
        prob = torch.sigmoid(output).item()
        
        cam_heatmap = None
        if generate_cam:
            self.model.zero_grad()
            output.backward()
            
            if self.gradients is not None and self.activations is not None:
                # Global average pooling on gradients
                weights = torch.mean(self.gradients, dim=(2, 3), keepdim=True)
                cam = torch.sum(weights * self.activations, dim=1).squeeze(0)
                cam = F.relu(cam).cpu().numpy()
                if np.max(cam) > 0:
                    cam = (cam - np.min(cam)) / (np.max(cam) - np.min(cam) + 1e-8)
                else:
                    cam = np.zeros_like(cam)
                cam_heatmap = cv2.resize(cam, pil_img.size, interpolation=cv2.INTER_LINEAR)
                
        return {
            "defect_confidence": float(np.round(prob, 4)),
            "is_defect": bool(prob >= 0.50),
            "gradcam_heatmap": cam_heatmap
        }
