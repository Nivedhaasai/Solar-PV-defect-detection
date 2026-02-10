import streamlit as st
from PIL import Image
import os
import sys

# Add parent directory to path so we can import models if needed, though models_interface is in same dir
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from models_interface import YOLOv8Model, FasterRCNNModel

# Page Config
st.set_page_config(
    page_title="Solar PV Hotspot Detection",
    page_icon="☀️",
    layout="wide"
)

# --- Path Configurations ---
# Adjust these paths based on where the app is run from (relative to project root usually)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
YOLO_WEIGHTS_PATH = os.path.join(BASE_DIR, "models", "train2", "weights", "best.pt")
# Faster R-CNN weights path (User needs to save this file)
FASTER_RCNN_WEIGHTS_PATH = os.path.join(BASE_DIR, "models", "faster_rcnn_hotspot_detector.pth") 

# Metrics Images Paths (Using placeholders or YOLO generated ones)
YOLO_PR_CURVE_PATH = os.path.join(BASE_DIR, "models", "train2", "BoxPR_curve.png")
YOLO_CONF_MATRIX_PATH = os.path.join(BASE_DIR, "models", "train2", "confusion_matrix.png")
# Placeholder for Faster R-CNN metrics since they don't exist yet
FASTER_RCNN_PR_CURVE_PATH = os.path.join(BASE_DIR, "frontend","assets",  "Faster_RCNN_PR curve.png") # Reusing YOLO for demo if missing

# --- Initialize Models (Cached) ---
@st.cache_resource
def load_yolo_model():
    return YOLOv8Model(YOLO_WEIGHTS_PATH)

@st.cache_resource
def load_faster_rcnn_model():
    return FasterRCNNModel(FASTER_RCNN_WEIGHTS_PATH)

# --- Sidebar ---
st.sidebar.title("Model Settings")
model_choice = st.sidebar.selectbox(
    "Choose Detection Model",
    ["YOLOv8", "Faster R-CNN"]
)

conf_threshold = st.sidebar.slider(
    "Confidence Threshold",
    min_value=0.0,
    max_value=1.0,
    value=0.25,
    step=0.05
)

# --- Main Page ---
st.title("Solar PV Hotspot Detection")
st.markdown("""
This application detects hotspots in **Solar PV thermal images** using deep learning models.
Upload a thermal image to see the detection results.
""")

st.write("---")

uploaded_file = st.file_uploader(
    "Upload a Thermal Image of Solar PV Panel",
    type=["jpg", "png", "jpeg"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    
    # Run Detection
    if st.button("Run Hotspot Detection"):
        with st.spinner(f"Loading {model_choice} model and running detection..."):
            if model_choice == "YOLOv8":
                model = load_yolo_model()
                annotated_img, results = model.infer(image, conf_threshold)
            else:
                model = load_faster_rcnn_model()
                annotated_img, results = model.infer(image, conf_threshold)

        if annotated_img is not None:
            # --- Results Display ---
            tab1, tab2, tab3 = st.tabs(["Detection Output", "Performance Metrics", "PR Curves"])

            with tab1:
                col1, col2 = st.columns(2)
                with col1:
                    st.image(image, caption="Original Image", width="stretch")
                with col2:
                    st.image(annotated_img, caption=f"Detected Hotspots ({model_choice})", width="stretch")
            
            with tab2:
                st.subheader(f"Performance Metrics - {model_choice}")
                st.warning("⚠️ Note: These are pre-computed metrics on the test dataset.")
                
                # Mock Data for Display (Replace with actual loaded csv/json data later)
                if model_choice == "YOLOv8":
                    metrics = {
                        "Precision": 0.976,
                        "Recall": 0.992,
                        "mAP@0.5": 0.984,
                        "mAP@0.5-0.95": 0.882
                    }
                else:
                    metrics = {
                        "Precision": 0.967,
                        "Recall": 1.0,
                        "mAP@0.5": 0.9291,
                        "mAP@0.5-0.95": 0.829
                    }
                st.table(metrics)

            with tab3:
                st.subheader(f"Precision-Recall Curve - {model_choice}")
                if model_choice == "YOLOv8":
                    if os.path.exists(YOLO_PR_CURVE_PATH):
                        st.image(YOLO_PR_CURVE_PATH, caption="YOLOv8 PR Curve", width="stretch")
                        if os.path.exists(YOLO_CONF_MATRIX_PATH):
                             st.image(YOLO_CONF_MATRIX_PATH, caption="YOLOv8 Confusion Matrix", width="stretch")
                    else:
                        st.info("PR Curve image not found in models directory.")
                else:
                    st.image(FASTER_RCNN_PR_CURVE_PATH, caption="Faster R-CNN PR Curve", width="stretch")
                    # If you had one: st.image(FASTER_RCNN_PR_CURVE_PATH)

        else:
            st.error(results) # Show error message if model failed (e.g. missing weights)

else:
    st.info("Please upload an image to start.")
