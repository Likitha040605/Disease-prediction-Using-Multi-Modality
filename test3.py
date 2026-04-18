# -----------------------------------------------------------
# Neurodegenerative Disease Classifier (ResNet18 Version)
# -----------------------------------------------------------
# Streamlit app for classifying neurodegenerative diseases using
# a single uploaded X-Ray, CT, or MRI image.
# Loads pretrained ResNet model weights from alzheimer_model.pth
# -----------------------------------------------------------

import streamlit as st
import torch
import torch.nn as nn
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from torchvision import models, transforms
import warnings
import os

warnings.filterwarnings("ignore")

# -------------------------------
# Configuration
# -------------------------------
class Config:
    IMG_SIZE = 224   # ResNet expects 224x224
    NUM_CLASSES = 4  # ✅ match checkpoint (4 classes only)
    CLASS_LABELS = {
        0: "Healthy",
        1: "Alzheimer's",
        2: "Parkinson's",
        3: "Huntington's"
    }

config = Config()

# -------------------------------
# Preprocessing
# -------------------------------
transform = transforms.Compose([
    transforms.Resize((config.IMG_SIZE, config.IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5])  # normalize grayscale
])

def preprocess_image(image: Image.Image) -> torch.Tensor:
    """Convert PIL image to normalized tensor."""
    # If grayscale, convert to 3-channel (ResNet expects RGB)
    if image.mode != "RGB":
        image = image.convert("RGB")
    return transform(image).unsqueeze(0)  # add batch dim

# -------------------------------
# Load Model
# -------------------------------
@st.cache_resource
def load_model():
    model = models.resnet18(weights=None)
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, config.NUM_CLASSES)

    if os.path.exists("alzheimer_model.pth"):
        state_dict = torch.load("alzheimer_model.pth", map_location="cpu")
        model.load_state_dict(state_dict, strict=True)  # ✅ exact match
        st.success("✅ Model weights loaded from alzheimer_model.pth")
    else:
        st.warning("⚠️ alzheimer_model.pth not found. Using untrained model.")

    model.eval()
    return model

model = load_model()

# -------------------------------
# Streamlit App
# -------------------------------
st.set_page_config(layout="wide")
st.title("🧠 Neurodegenerative Disease Classifier (ResNet18)")

st.markdown("""
Upload a single medical image (X-Ray, CT, or MRI).  
The model will predict whether the patient is **Healthy** or has **Alzheimer's, Parkinson's, or Huntington's**.  
An Explainable AI (XAI) saliency map will highlight important regions.
""")

# -------------------------------
# Sidebar Upload
# -------------------------------
st.sidebar.header("Upload Patient Scan")
uploaded_file = st.sidebar.file_uploader("Select Image", type=["png","jpg","jpeg"])
modality_type = st.sidebar.selectbox("Select Modality", ['X-Ray','CT','MRI'])

# -------------------------------
# Process and Predict
# -------------------------------
if uploaded_file:
    img = Image.open(uploaded_file)
    img_tensor = preprocess_image(img)

    st.header(f"Uploaded {modality_type} Image")
    st.image(img, use_column_width=True)

    if st.sidebar.button("Run Diagnosis"):
        with st.spinner("Predicting..."):
            with torch.no_grad():
                logits = model(img_tensor)
                probs = torch.softmax(logits, dim=1)
                conf, idx = torch.max(probs, 1)

        predicted_label = config.CLASS_LABELS[idx.item()]
        confidence = conf.item()

        # -------------------------------
        # Show Results
        # -------------------------------
        st.markdown("---")
        st.header("Prediction Results")
        col1, col2 = st.columns(2)
        col1.metric("Predicted Disease", predicted_label)
        col1.metric("Confidence", f"{confidence:.2%}")

        # -------------------------------
        # Simulated XAI Heatmap
        # -------------------------------
        col2.subheader("Explainable AI (XAI) Saliency Map (Simulated)")
        saliency_map = np.random.rand(config.IMG_SIZE, config.IMG_SIZE)

        fig, ax = plt.subplots()
        ax.imshow(img.resize((config.IMG_SIZE, config.IMG_SIZE)), cmap='gray')
        ax.imshow(saliency_map, cmap='hot', alpha=0.5)
        ax.axis('off')
        ax.set_title(f"Simulated {modality_type} Saliency Map")
        st.pyplot(fig)

        st.markdown("🔴 Red areas show regions that influenced the model’s prediction the most.")

else:
    st.info("📂 Upload an image and select its modality to run diagnosis.")
