# Soil Classification AI System

A college-level full-stack project for:
- soil image classification using MobileNet, EfficientNet, and Xception
- soil texture and moisture estimation
- rule-based crop recommendation
- model evaluation with per-class metrics and confusion matrix

## Project Structure

```text
backend/
frontend/
dataset/
```

Frontend files:
- `frontend/index.html`
- `frontend/styles.css`
- `frontend/script.js`

## Features

- FastAPI backend for prediction
- Plain HTML/CSS/JS frontend for image upload
- Soil output:
  - soil type
  - texture
  - moisture level
  - confidence score with confidence level (high / medium / low)
  - top 3 soil predictions
  - patch-based voting using local image crops
- Crop recommendation:
  - top 3 crops
  - short reason for each crop
- Model evaluation:
  - MobileNet (torchvision MobileNetV2)
  - EfficientNet (torchvision EfficientNet-B0)
  - Xception-style CNN (custom depthwise separable convolutions)
  - overall accuracy and macro F1
  - per-class precision, recall, F1
  - most confused class pairs
  - confusion matrix

## System Pipeline

```text
Image
  ->
CNN Model (MobileNet / EfficientNet / Xception)
  ->
Soil Type + Texture + Moisture Level
  ->
Rule-based Crop Recommendation
  ->
Final Output (with confidence level)
```

### Flow Explanation

1. The user uploads a soil image from the frontend.
2. The backend sends the image to the CNN model.
3. The CNN predicts the soil type on the full image and on local patches.
4. Patch-based voting blends local texture evidence with the full-image prediction.
5. Simple rules convert the soil type into texture and moisture level.
6. Another rule-based function recommends the top 3 crops.
7. The system shows the final result with soil details, confidence level, patch voting, and crop suggestions.
8. If confidence is below 40%, a low-confidence warning is shown.

## Dataset Format

Use image folders only. No CSV or tabular dataset is needed.

```text
dataset/
  Train/
    Alluvial soil/
    Black Soil/
    Cinder Soil/
    Clay soil/
    Laterite Soil/
    Peat Soil/
    Red soil/
    Yellow Soil/
  test/
    Alluvial soil/
    Black Soil/
    Cinder Soil/
    Clay soil/
    Laterite Soil/
    Peat Soil/
    Red soil/
    Yellow Soil/
```

This repo also supports the current legacy folder `Dataset/` so the existing images still work.

## Install

```bash
pip install -r requirements.txt
```

## Run Backend

```bash
uvicorn backend.app:app --host 0.0.0.0 --port 8000 --reload
```

## Run Frontend

The frontend is plain HTML, CSS, and JavaScript and is served by FastAPI.
After starting the backend, open:

```text
http://127.0.0.1:8000
```

## Train And Evaluate Models

### Recommended full training (MobileNet + EfficientNet)

```bash
python -m backend.train_and_evaluate --model both --epochs 25
```

### Train only MobileNet

```bash
python -m backend.train_and_evaluate --model mobilenet --epochs 25
```

### Train only EfficientNet

```bash
python -m backend.train_and_evaluate --model efficientnet --epochs 25
```

### Train only Xception

```bash
python -m backend.train_and_evaluate --model xception --epochs 25
```

### Quick smoke test with fewer images

```bash
python -m backend.train_and_evaluate --model mobilenet --epochs 2 --limit-train 40 --limit-test 20
```

### Training CLI Options

| Flag | Default | Description |
|------|---------|-------------|
| `--model` | `both` | `mobilenet`, `efficientnet`, `xception`, or `both` (MobileNet + EfficientNet) |
| `--epochs` | `25` | Total training epochs |
| `--batch-size` | `16` | Batch size |
| `--learning-rate` | `0.001` | Peak learning rate for classifier head |
| `--unfreeze-epoch` | `4` | Epoch at which backbone layers are unfrozen for fine-tuning |
| `--gamma` | `2.0` | Focal loss gamma (0 = standard cross-entropy) |
| `--label-smoothing` | `0.1` | Label smoothing factor |
| `--limit-train` | `0` | Limit training images (0 = use all) |
| `--limit-test` | `0` | Limit test images (0 = use all) |
| `--resume` | off | Resume from existing checkpoint |

## Training Improvements

The training pipeline includes several techniques to reduce confusion between similar soil types:

1. **Two-phase training**: Phase 1 (warmup) trains only the classifier head for a few epochs, then Phase 2 unfreezes the last backbone blocks for fine-tuning with a lower learning rate.

2. **Focal Loss**: Down-weights easy examples so the model focuses on the hard-to-distinguish pairs (e.g. Peat vs Clay, Alluvial vs Red).

3. **Strong data augmentation**: Random crop, flip (H+V), rotation, color jitter, affine, grayscale, Gaussian blur, and random erasing — forces the model to learn texture patterns instead of memorising color cues.

4. **AdamW optimizer** with weight decay regularisation and **CosineAnnealingWarmRestarts** learning rate scheduler.

5. **Gradient clipping** to prevent exploding gradients during fine-tuning.

6. **Weighted sampling** and **class weights** to handle class imbalance.

7. **Label smoothing** to prevent overconfident predictions.

## Evaluation Output

After training, the project saves:

- `backend/models/soil_mobilenet.pth`
- `backend/models/soil_efficientnet.pth`
- `backend/models/soil_xception.pth`
- `backend/results/{model}_metrics.json`
- `backend/results/{model}_detailed_metrics.json` (per-class precision, recall, F1)
- `backend/results/{model}_confusion_matrix.txt`

## Serving a Specific Model

By default the backend serves MobileNet. To serve EfficientNet:

```bash
set MODEL_NAME=efficientnet
uvicorn backend.app:app --host 0.0.0.0 --port 8000 --reload
```

## Notes

- MobileNet uses `torchvision` MobileNetV2.
- EfficientNet uses `torchvision` EfficientNet-B0.
- Xception is implemented here as a simple Xception-style CNN using depthwise separable convolutions.
- The crop recommendation is fully rule-based.
- The code is kept practical for a college-level project.
