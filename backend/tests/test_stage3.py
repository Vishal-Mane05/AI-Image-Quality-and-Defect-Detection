import pytest
import torch
import numpy as np

from backend.app.ml.cnn_model import DefectCNN

def test_cnn_model_forward():
    model = DefectCNN(pretrained=False)
    model.eval()
    
    # 224x224 RGB dummy image batch
    dummy = torch.randn(2, 3, 224, 224)
    out = model(dummy)
    
    assert out.shape == (2, 1)
    assert not torch.isnan(out).any()

def test_cnn_cam_target_layer():
    model = DefectCNN(pretrained=False)
    layer = model.get_cam_target_layer()
    assert layer is not None
