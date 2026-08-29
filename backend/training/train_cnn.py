"""
CNN Defect Classifier Training & Standalone Evaluation (Stage 3)

Performs:
1. Loads PyTorch Dataset from dataset_manifest.json with standard ImageNet preprocessing:
   (Resize 224x224, Normalize with ImageNet mean/std).
2. Fine-tunes DefectCNN with BCEWithLogitsLoss and AdamW optimizer with CosineAnnealingLR.
3. Computes standalone ROC-AUC, Accuracy, Precision, Recall, and F1 on held-out test split.
4. Saves model weights to models/defect_mobilenetv2.pth.
"""

import os
import json
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from pathlib import Path
import numpy as np
from tqdm import tqdm
from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

from backend.app.ml.cnn_model import DefectCNN

MANIFEST_PATH = Path("data/processed/dataset_manifest.json")
MODELS_DIR = Path("models")
WEIGHTS_PATH = MODELS_DIR / "defect_mobilenetv2.pth"
STAGE3_METRICS_PATH = MODELS_DIR / "stage3_cnn_metrics.json"


class DefectDataset(Dataset):
    def __init__(self, manifest_items, transform=None):
        self.items = manifest_items
        self.transform = transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        item = self.items[idx]
        img_path = item["image_path"]
        img = Image.open(img_path).convert("RGB")
        
        if self.transform:
            img = self.transform(img)
            
        label = 1.0 if item.get("is_defect", False) else 0.0
        return img, torch.tensor(label, dtype=torch.float32)


def get_transforms():
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    return train_transform, val_transform


def train_cnn(epochs: int = 5, batch_size: int = 32, lr: float = 1e-4):
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device for CNN training: {device}")
    
    with open(MANIFEST_PATH, "r") as f:
        manifest = json.load(f)
        
    train_items = [x for x in manifest if x["split"] == "train"]
    val_items = [x for x in manifest if x["split"] == "val"]
    test_items = [x for x in manifest if x["split"] == "test"]
    
    print(f"Dataset split items -> Train: {len(train_items)}, Val: {len(val_items)}, Test: {len(test_items)}")
    
    train_tf, val_tf = get_transforms()
    train_dataset = DefectDataset(train_items, transform=train_tf)
    val_dataset = DefectDataset(val_items, transform=val_tf)
    test_dataset = DefectDataset(test_items, transform=val_tf)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    
    # Calculate positive class weight for BCE loss
    pos_count = sum(1 for x in train_items if x.get("is_defect", False))
    neg_count = len(train_items) - pos_count
    pos_weight_val = neg_count / max(1, pos_count)
    pos_weight = torch.tensor([pos_weight_val], dtype=torch.float32).to(device)
    print(f"Class counts in Train -> Defect: {pos_count}, Normal: {neg_count} | pos_weight: {pos_weight_val:.2f}")
    
    model = DefectCNN(pretrained=True).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=lr, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    
    best_val_loss = float("inf")
    
    print("\n--- Starting CNN Defect Model Fine-Tuning ---")
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for images, targets in tqdm(train_loader, desc=f"Epoch {epoch}/{epochs} [Train]"):
            images = images.to(device)
            targets = targets.to(device).unsqueeze(1)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * images.size(0)
            
        scheduler.step()
        train_loss /= len(train_dataset)
        
        # Validation
        model.eval()
        val_loss = 0.0
        val_targets = []
        val_probs = []
        
        with torch.no_grad():
            for images, targets in val_loader:
                images = images.to(device)
                targets = targets.to(device).unsqueeze(1)
                outputs = model(images)
                loss = criterion(outputs, targets)
                val_loss += loss.item() * images.size(0)
                
                probs = torch.sigmoid(outputs).cpu().numpy().flatten()
                val_probs.extend(probs)
                val_targets.extend(targets.cpu().numpy().flatten())
                
        val_loss /= len(val_dataset)
        val_auc = roc_auc_score(val_targets, val_probs)
        print(f"Epoch {epoch}/{epochs} -> Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val ROC-AUC: {val_auc:.4f}")
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), WEIGHTS_PATH)
            print(f"  --> Saved best model checkpoint to {WEIGHTS_PATH}")
            
    # Evaluation on held-out test set
    print("\n--- Evaluating Best Model on Held-out Test Set ---")
    model.load_state_dict(torch.load(WEIGHTS_PATH, map_location=device))
    model.eval()
    
    test_targets = []
    test_probs = []
    
    with torch.no_grad():
        for images, targets in tqdm(test_loader, desc="Testing"):
            images = images.to(device)
            outputs = model(images)
            probs = torch.sigmoid(outputs).cpu().numpy().flatten()
            test_probs.extend(probs)
            test_targets.extend(targets.numpy().flatten())
            
    test_targets = np.array(test_targets)
    test_probs = np.array(test_probs)
    test_preds = (test_probs >= 0.50).astype(int)
    
    auc = float(roc_auc_score(test_targets, test_probs))
    acc = float(accuracy_score(test_targets, test_preds))
    prec = float(precision_score(test_targets, test_preds, zero_division=0))
    rec = float(recall_score(test_targets, test_preds, zero_division=0))
    f1 = float(f1_score(test_targets, test_preds, zero_division=0))
    cm = confusion_matrix(test_targets, test_preds).tolist()
    
    print("\n================ CNN DEFECT TEST METRICS ================")
    print(f"  ROC-AUC:   {auc:.4f}")
    print(f"  Accuracy:  {acc:.4f}")
    print(f"  Precision: {prec:.4f}")
    print(f"  Recall:    {rec:.4f}")
    print(f"  F1-Score:  {f1:.4f}")
    print(f"  Confusion Matrix (Rows: True, Cols: Pred [Normal, Defect]):")
    print(f"  {cm}")
    print("=========================================================")
    
    metrics = {
        "model_architecture": "MobileNetV2",
        "roc_auc": auc,
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1_score": f1,
        "confusion_matrix": cm,
        "weights_path": str(WEIGHTS_PATH.as_posix()),
        "test_sample_count": len(test_targets)
    }
    
    with open(STAGE3_METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Saved Stage 3 CNN metrics to {STAGE3_METRICS_PATH}")
    return metrics


if __name__ == "__main__":
    train_cnn(epochs=5, batch_size=32, lr=1e-4)
