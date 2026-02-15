# Solar PV Hotspot Detection

Detecting hotspots in solar photovoltaic panels from thermal images using **YOLOv8** and **Faster R-CNN**.

Hotspots are localized overheating zones on solar panels that reduce efficiency and can cause permanent damage. This project trains two object detection models to automatically spot them in infrared/thermal imagery, and provides a Streamlit web app for easy inference.

---

## What's Inside

```
frontend/
  app.py                  # Streamlit web interface
  models_interface.py     # Inference wrappers for both models
  requirements.txt        # Python dependencies
  assets/                 # PR curve images for the UI

models/
  Faster_R_CNN_Solar_PV_Hotspot.ipynb   # Training notebook (Google Colab)
  faster_rcnn_hotspot_detector.pth      # Trained Faster R-CNN weights (not in repo, see below)
  train2/
    weights/
      best.pt             # Best YOLOv8 checkpoint
      last.pt             # Final YOLOv8 checkpoint
    results.csv           # Training logs (25 epochs)
    confusion_matrix.png  # YOLOv8 confusion matrix
    BoxPR_curve.png       # YOLOv8 PR curve
    ...                   # Other training plots
```

---

## Models

### YOLOv8 (Nano)

YOLOv8 is a single-stage object detector from Ultralytics — it predicts bounding boxes and class probabilities in one forward pass, which makes it really fast. We used the **nano** variant (`yolov8n.pt`) since the task only has one class (hotspot) and the dataset isn't huge, so a lightweight model is more than enough.

**Training details:**
- Started from `yolov8n.pt` weights (pretrained on COCO)
- Trained for **25 epochs** on 640×640 thermal images
- Batch size: 16, optimizer: auto (AdamW)
- Dataset format: YOLO-format `.txt` labels with normalized bbox coordinates
- Training was done on CPU (took ~4 hours total based on the logs)

**How it improved over training:**
- The model started around 0.93 mAP@0.5 in the first few epochs
- By epoch 7, precision jumped to 0.94 and recall hit 0.976
- From epoch 14 onward, it consistently held above 0.98 mAP@0.5
- Best checkpoint was saved at epoch 19 with **mAP@0.5 = 0.988**

**Final metrics (epoch 25, validation set):**

| Metric | Score |
|--------|-------|
| Precision | 0.976 |
| Recall | 0.992 |
| mAP@0.5 | 0.981 |
| mAP@0.5-0.95 | 0.878 |

The training artifacts (confusion matrix, PR curves, F1 curve, training batch visualizations) are all saved under `models/train2/`.

---

### Faster R-CNN

Faster R-CNN is a two-stage detector — it first generates region proposals using a Region Proposal Network (RPN), then classifies and refines each proposal. It's generally more accurate for smaller objects but slower than single-stage detectors like YOLO.

**Training details:**
- Backbone: ResNet-50 with Feature Pyramid Network (`fasterrcnn_resnet50_fpn`)
- Started from COCO pretrained weights, replaced the classification head for 2 classes (background + hotspot)
- Trained for **10 epochs** on Google Colab with a T4 GPU
- Optimizer: SGD (lr=0.005, momentum=0.9, weight_decay=0.0005)
- LR scheduler: StepLR (step_size=3, gamma=0.1)
- Batch size: 2 (limited by GPU memory)
- Dataset format: Pascal VOC-style XML annotations

**Final metrics (test set):**

| Metric | Score |
|--------|-------|
| Precision | 0.967 |
| Recall | 1.000 |
| mAP@0.5 | 0.929 |

The full training and evaluation code is in `models/Faster_R_CNN_Solar_PV_Hotspot.ipynb`. It includes custom IoU computation, precision-recall curve plotting, and visual predictions on test images.

---

### YOLOv8 vs Faster R-CNN — Head-to-Head Comparison

| | YOLOv8 (Nano) | Faster R-CNN (ResNet-50) |
|---|---|---|
| **Architecture** | Single-stage (anchor-free) | Two-stage (RPN + classifier) |
| **Precision** | 0.976 | 0.967 |
| **Recall** | 0.992 | 1.000 |
| **mAP@0.5** | 0.981 | 0.929 |
| **mAP@0.5-0.95** | 0.878 | — |
| **Epochs trained** | 25 | 10 |
| **Training time** | ~4 hrs (CPU) | ~15 min (GPU) |
| **Model size** | ~6 MB | ~158 MB |
| **Inference speed** | Fast (real-time capable) | Slower (heavier backbone) |
| **Best for** | Quick deployment, edge devices | When you need high recall |

**Takeaway:** YOLOv8 wins on overall accuracy (higher mAP and precision) and is 26x smaller in model size. Faster R-CNN has a slight edge in recall (catches every single hotspot) but at the cost of lower precision and a much larger model. For a production deployment where speed and size matter, YOLOv8 is the clear pick. If missing even one hotspot is unacceptable (like safety-critical inspections), Faster R-CNN's perfect recall makes it worth considering.

---

## Dataset

The dataset consists of annotated thermal images of solar PV panels with bounding boxes around hotspot regions.

- **YOLOv8** — uses YOLO-format labels (`.txt` files with class + bbox coordinates), organized via a `data.yaml` config
- **Faster R-CNN** — uses Pascal VOC-format XML annotations (`<object>` → `<bndbox>`)

The dataset is not included in this repo. It was sourced from Roboflow / Google Drive during training.

---

## Running the App

### Prerequisites

- Python 3.10+ (tested on 3.14)
- The YOLOv8 weights are included in the repo (`models/train2/weights/best.pt`)
- For Faster R-CNN, you need `faster_rcnn_hotspot_detector.pth` placed in `models/` (see note below)

### Setup

```bash
# Clone the repo
git clone https://github.com/Nivedhaasai/Solar-PV-defect-detection.git
cd Solar-PV-defect-detection

# Create a virtual environment
python -m venv .venv

# Activate it
# Windows:
.venv\Scripts\activate
# Linux/Mac:
source .venv/bin/activate

# Install dependencies
pip install -r frontend/requirements.txt

# Install PyTorch (CPU)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# Or with CUDA (if you have a GPU):
# pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

### Run

```bash
streamlit run frontend/app.py
```

Open `http://localhost:8501` in your browser. Upload a thermal image, pick a model, set the confidence threshold, and hit **Run Hotspot Detection**.

---

## About the Faster R-CNN Weights

The `faster_rcnn_hotspot_detector.pth` file is ~158 MB and exceeds GitHub's file size limit, so it's not in this repo. To use the Faster R-CNN model:

1. Train it yourself using the provided notebook (`models/Faster_R_CNN_Solar_PV_Hotspot.ipynb`) on Google Colab
2. Save the resulting `state_dict` as `models/faster_rcnn_hotspot_detector.pth`

The YOLOv8 model works out of the box without any extra downloads.

---

## Screenshots

The app has three tabs after running detection:

1. **Detection Output** — side-by-side view of original vs annotated image with bounding boxes
2. **Performance Metrics** — precision, recall, mAP scores for the selected model
3. **PR Curves** — precision-recall curves and confusion matrices

---

## Tech Stack

- **YOLOv8** (Ultralytics) — real-time object detection
- **Faster R-CNN** (torchvision) — two-stage object detection
- **Streamlit** — web UI
- **OpenCV** — image processing
- **PyTorch** — deep learning framework

---

## License

This project was built for academic/research purposes.
