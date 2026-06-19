"""
predict.py — Inference script for the Scene Classification model.

Usage:
    python predict.py <folder_path> [--output predictions.csv] [--model best_model.pth]

The script:
    1. Loads the trained PyTorch model (best_model.pth)
    2. Applies the same preprocessing (resize, normalise) used during training
    3. Outputs a CSV with columns: filename, predicted_label (class name)
"""

import argparse
import sys
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image


# -------------------------------------------------------------------------
# Model definition — must match the architecture used during training
# -------------------------------------------------------------------------
class SceneCNN(nn.Module):
    """
    Lightweight 3-block CNN for 6-class scene classification.
    """

    def __init__(self, num_classes=6):
        super().__init__()

        self.block1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

        self.block2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

        self.block3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

        self.gap = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(128, num_classes)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.gap(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x


# -------------------------------------------------------------------------
# Preprocessing — same as validation transform in training
# -------------------------------------------------------------------------
IMG_SIZE = 150

inference_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])


# -------------------------------------------------------------------------
# Main
# -------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Predict scene classes for images in a folder."
    )
    parser.add_argument(
        "folder_path",
        type=str,
        help="Path to folder containing images to classify.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="predictions.csv",
        help="Path for output CSV (default: predictions.csv).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="best_model.pth",
        help="Path to model checkpoint (default: best_model.pth).",
    )

    args = parser.parse_args()

    if not os.path.isdir(args.folder_path):
        print(f"Error: Folder not found: {args.folder_path}", file=sys.stderr)
        sys.exit(1)

    # Load model
    print(f"Loading model from: {args.model}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.model, map_location=device, weights_only=False)

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
        num_classes = checkpoint.get("num_classes", 6)
        class_names = checkpoint.get("class_names",
            ["buildings", "forest", "glacier", "mountain", "sea", "street"])
    else:
        state_dict = checkpoint
        num_classes = 6
        class_names = ["buildings", "forest", "glacier", "mountain", "sea", "street"]

    model = SceneCNN(num_classes=num_classes)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    print(f"  Classes: {class_names}")

    # Collect image files
    valid_ext = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}
    image_files = sorted([
        f for f in os.listdir(args.folder_path)
        if os.path.splitext(f)[1].lower() in valid_ext
    ])

    if not image_files:
        print(f"No images found in {args.folder_path}")
        sys.exit(1)

    print(f"  Found {len(image_files)} images")

    # Predict
    filenames = []
    predictions = []

    for img_name in image_files:
        img_path = os.path.join(args.folder_path, img_name)
        try:
            img = Image.open(img_path).convert("RGB")
            img_tensor = inference_transform(img).unsqueeze(0).to(device)

            with torch.no_grad():
                outputs = model(img_tensor)
                _, pred = torch.max(outputs, 1)

            predicted_label = class_names[pred.item()]
            filenames.append(img_name)
            predictions.append(predicted_label)
        except Exception as e:
            print(f"  Warning: skipping {img_name} ({e})")

    # Save CSV
    output_df = pd.DataFrame({
        "filename": filenames,
        "predicted_label": predictions,
    })
    output_df.to_csv(args.output, index=False)

    print(f"\nPredictions saved to: {args.output}")
    print(f"  Total predictions: {len(predictions)}")

    # Summary
    from collections import Counter
    counts = Counter(predictions)
    print("\n  Prediction distribution:")
    for cls in class_names:
        print(f"    {cls:12s}: {counts.get(cls, 0)}")


if __name__ == "__main__":
    main()
