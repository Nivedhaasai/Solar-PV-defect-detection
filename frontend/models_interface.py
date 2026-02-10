import os
import torch
import torchvision
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from ultralytics import YOLO
from PIL import Image
import numpy as np
import cv2

class YOLOv8Model:
    def __init__(self, model_path):
        """
        Initialize the YOLOv8 model.
        """
        self.model_path = model_path
        self.model = None
        try:
            print(f"Loading YOLOv8 model from {model_path}...")
            self.model = YOLO(model_path)
            print("YOLOv8 model loaded successfully.")
        except Exception as e:
            print(f"Error loading YOLOv8 model: {e}")

    def infer(self, image, conf_threshold=0.25):
        """
        Run inference on an image.
        Returns the annotated image (numpy array) and results.
        """
        if self.model is None:
            return None, "Model not loaded."

        # Run inference
        results = self.model(image, conf=conf_threshold)
        
        # Plot results on the image (returns BGR numpy array)
        annotated_image = results[0].plot()
        
        # Convert BGR to RGB for Streamlit/PIL
        annotated_image_rgb = cv2.cvtColor(annotated_image, cv2.COLOR_BGR2RGB)
        
        return annotated_image_rgb, results

class FasterRCNNModel:
    def __init__(self, model_path, num_classes=2):
        """
        Initialize the Faster R-CNN model.
        Current implementation expects a state_dict at `model_path`.
        """
        self.model_path = model_path
        self.device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
        self.model = self._build_model(num_classes)
        self.loaded = False

        if os.path.exists(model_path):
            try:
                print(f"Loading Faster R-CNN weights from {model_path}...")
                state_dict = torch.load(model_path, map_location=self.device)
                self.model.load_state_dict(state_dict)
                self.model.to(self.device)
                self.model.eval()
                self.loaded = True
                print("Faster R-CNN model loaded successfully.")
            except Exception as e:
                print(f"Error loading Faster R-CNN weights: {e}")
        else:
            print(f"Warning: Faster R-CNN weights file not found at {model_path}")

    def _build_model(self, num_classes):
        """
        Builds the Faster R-CNN model architecture as defined in the training notebook.
        """
        # Load pretrained Faster R-CNN
        model = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights=None) # Start with no weights, structure only
        
        # Replace classifier for 1 class + background
        # num_classes = 2 # 1 hotspot + background
        in_features = model.roi_heads.box_predictor.cls_score.in_features
        model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
        
        return model

    def infer(self, image, conf_threshold=0.5):
        """
        Run inference on an image (PIL Image).
        Draws bounding boxes on the image.
        """
        if not self.loaded:
            return None, "Model weights not found."

        # Preprocess image
        image = image.convert("RGB")
        transform = torchvision.transforms.Compose([
            torchvision.transforms.ToTensor()
        ])
        
        image_tensor = transform(image).to(self.device)
        image_tensor = image_tensor.unsqueeze(0) # Add batch dimension

        with torch.no_grad():
            predictions = self.model(image_tensor)

        # Post-process predictions
        # Keep boxes with scores > threshold
        pred = predictions[0]
        boxes = pred['boxes'].cpu().numpy()
        scores = pred['scores'].cpu().numpy()
        
        keep_indices = scores > conf_threshold
        boxes = boxes[keep_indices]
        scores = scores[keep_indices]

        # Draw boxes on the image using OpenCV
        # Convert PIL to Numpy/OpenCV format (RGB -> BGR for drawing, then back usually, but we work in RGB for streamlit)
        image_np = np.array(image)
        # Ensure image is writable (since PIL to NP sometimes is read-only)
        image_np = image_np.copy()
        
        for box, score in zip(boxes, scores):
            xmin, ymin, xmax, ymax = box.astype(int)
            # Draw rectangle
            cv2.rectangle(image_np, (xmin, ymin), (xmax, ymax), (255, 0, 0), 2) # Red Box
            # Draw label
            label = f"Hotspot: {score:.2f}"
            cv2.putText(image_np, label, (xmin, ymin - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

        return image_np, predictions
