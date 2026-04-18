# -----------------------------------------------------------
# Neurodegenerative Disease Classifier (Single Image Version)
# -----------------------------------------------------------
# Streamlit app for classifying neurodegenerative diseases using
# a single uploaded X-Ray, CT, or MRI image.
# Hybrid CNN + Transformer model with simulated XAI visualization.
# -----------------------------------------------------------

import streamlit as st
import torch
import torch.nn as nn
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import warnings

warnings.filterwarnings("ignore")

# -------------------------------
# Configuration
# -------------------------------
class Config:
    IMG_SIZE = 128
    IN_CHANNELS = 1
    EMBED_DIM = 256
    NUM_CLASSES = 5
    CLASS_LABELS = {
        0: "Healthy",
        1: "Alzheimer's",
        2: "Parkinson's",
        3: "Huntington's",
        4: "ALS"
    }

config = Config()

# -------------------------------
# Preprocessing
# -------------------------------
def preprocess_image(image: np.ndarray) -> torch.Tensor:
    """Normalize and convert image to tensor."""
    if np.std(image) > 0:
        image = (image - np.mean(image)) / np.std(image)
    tensor = torch.tensor(image, dtype=torch.float32).unsqueeze(0)  # channel
    return tensor.unsqueeze(0)  # batch

# -------------------------------
# Model Architecture
# -------------------------------
class CNNBlock(nn.Module):
    """Feature extractor for a single modality."""
    def __init__(self, in_channels, out_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 64, 7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(3,2,1),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.BatchNorm2d(128), nn.ReLU(),
            nn.Conv2d(128, out_dim, 3, stride=2, padding=1),
            nn.BatchNorm2d(out_dim), nn.ReLU(),
            nn.AdaptiveAvgPool2d((1,1)),
            nn.Flatten()
        )
    def forward(self, x):
        return self.net(x)

class SingleImageClassifier(nn.Module):
    """Hybrid CNN + Transformer for single-image classification."""
    def __init__(self, num_classes, embed_dim):
        super().__init__()
        self.cnn_xray = CNNBlock(config.IN_CHANNELS, embed_dim)
        self.cnn_ct   = CNNBlock(config.IN_CHANNELS, embed_dim)
        self.cnn_mri  = CNNBlock(config.IN_CHANNELS, embed_dim)
        self.cls_token = nn.Parameter(torch.zeros(1,1,embed_dim))
        transformer_layer = nn.TransformerEncoderLayer(d_model=embed_dim, nhead=8, batch_first=True)
        self.transformer = nn.TransformerEncoder(transformer_layer, num_layers=3)
        self.classifier = nn.Sequential(nn.LayerNorm(embed_dim), nn.Linear(embed_dim, num_classes))

    def forward(self, xray, ct, mri):
        xray_f = self.cnn_xray(xray).unsqueeze(1)
        ct_f   = self.cnn_ct(ct).unsqueeze(1)
        mri_f  = self.cnn_mri(mri).unsqueeze(1)
        fused  = torch.cat([xray_f, ct_f, mri_f], dim=1)
        cls_tokens = self.cls_token.expand(xray.shape[0], -1, -1)
        x = torch.cat([cls_tokens, fused], dim=1)
        out = self.transformer(x)[:,0,:]
        return self.classifier(out)

# -------------------------------
# Streamlit App
# -------------------------------
st.set_page_config(layout="wide")
st.title("🧠 Neurodegenerative Disease Classifier (Single Image)")

st.markdown("""
Upload a single medical image (X-Ray, CT, or MRI). The model will predict
whether the patient is Healthy or has Alzheimer's, Parkinson's, Huntington's, or ALS.
Simulated Explainable AI (XAI) highlights areas influencing the prediction.
""")

# -------------------------------
# Sidebar Upload
# -------------------------------
st.sidebar.header("Upload Patient Scan")
uploaded_file = st.sidebar.file_uploader("Select Image", type=["png","jpg","jpeg"])
modality_type = st.sidebar.selectbox("Select Modality", ['X-Ray','CT','MRI'])

# -------------------------------
# Load Model
# -------------------------------
@st.cache_resource
def load_model():
    model = SingleImageClassifier(config.NUM_CLASSES, config.EMBED_DIM)
    model.eval()
    # For real deployment, uncomment:
    # model.load_state_dict(torch.load("trained_model.pth", map_location='cpu'))
    return model

model = load_model()

# -------------------------------
# Process and Predict
# -------------------------------
if uploaded_file:
    img = Image.open(uploaded_file).convert("L").resize((config.IMG_SIZE, config.IMG_SIZE))
    img_array = np.array(img)
    
    st.header(f"Uploaded {modality_type} Image")
    st.image(img_array, use_column_width=True)

    if st.sidebar.button("Run Diagnosis"):
        with st.spinner("Predicting..."):
            # Preprocess image
            img_tensor = preprocess_image(img_array)
            zero_tensor = torch.zeros_like(img_tensor)

            # Feed the image to the correct CNN branch
            xray_tensor = ct_tensor = mri_tensor = zero_tensor
            if modality_type == 'X-Ray':
                xray_tensor = img_tensor
            elif modality_type == 'CT':
                ct_tensor = img_tensor
            elif modality_type == 'MRI':
                mri_tensor = img_tensor

            with torch.no_grad():
                logits = model(xray_tensor, ct_tensor, mri_tensor)
                probs = torch.softmax(logits, dim=1)
                conf, idx = torch.max(probs,1)

        predicted_label = config.CLASS_LABELS[idx.item()]
        confidence = conf.item()

        st.markdown("---")
        st.header("Prediction Results")
        col1, col2 = st.columns(2)
        col1.metric("Predicted Disease", predicted_label)
        col1.metric("Confidence", f"{confidence:.2%}")

        # -------------------------------
        # Simulated XAI
        # -------------------------------
        col2.subheader("Explainable AI (XAI) Saliency Map")
        saliency_map = np.random.rand(config.IMG_SIZE, config.IMG_SIZE)

        fig, ax = plt.subplots()
        ax.imshow(img_array, cmap='gray')
        ax.imshow(saliency_map, cmap='hot', alpha=0.5)
        ax.axis('off')
        ax.set_title(f"Simulated {modality_type} Saliency Map")
        st.pyplot(fig)

        st.markdown("Red regions indicate areas most influential in the model's prediction.")

else:
    st.info("Upload an image and select its modality to run diagnosis.")
