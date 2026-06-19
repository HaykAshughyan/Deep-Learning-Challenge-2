# Scene Classification with a Custom CNN (Deep Learning — Challenge 2)

A lightweight convolutional neural network (**PyTorch**, no pretrained backbone) that
classifies natural-scene images into six categories — *buildings, forest, glacier,
mountain, sea, street* — on the **Intel Image Classification** dataset (14,034 train /
3,000 validation images). Built for Challenge 2 of the CCS6611 Deep Learning module.

## Contents

| Path | Description |
|------|-------------|
| `Challenge 2/scene_classification.ipynb` | Full training notebook |
| `Challenge 2/predict.py` | Inference script (predicts a folder of images) |
| `Challenge 2/best_model.pth` | Trained model checkpoint |
| `Challenge 2/training_curves.png`, `confusion_matrix.png` | Saved figures |
| `CCS6611-DeepLearning-C2.pdf` | Assessment brief |

## Dataset

Not included in the repo (~400 MB; see `.gitignore`). Download from
[Kaggle](https://www.kaggle.com/datasets/puneet6060/intel-image-classification) and place it
as `Intel Image Classification Dataset/seg_train/...` and `.../seg_test/...`.

## Approach

- **Architecture** — 3 conv blocks (`32 → 64 → 128`, each Conv→BN→ReLU→MaxPool) →
  Global Average Pooling → `Linear(6)`. Only **94,470** parameters.
- **Augmentation** — random horizontal flip, ±15° rotation, mild colour jitter;
  ImageNet mean/std normalisation. No augmentation on validation.
- **Imbalance** — inverse-frequency class weights in `CrossEntropyLoss`.
- **Training** — Adam (lr=1e-3) + ReduceLROnPlateau, 30 epochs, best-checkpoint on macro F1.

## Result

Validation **macro F1 ≈ 0.871**.

## Running

```bash
pip install torch torchvision pandas numpy scikit-learn matplotlib pillow
# Inference on a folder of images:
cd "Challenge 2"
python predict.py <folder_of_images> --output predictions.csv
```
