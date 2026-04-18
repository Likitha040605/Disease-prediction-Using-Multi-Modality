# Disease-prediction-Using-Multi-Modality
MRI-Based Deep Learning Framework for Classification of Multi-Centre Neurological Conditions.
 My Deep Learning Model

## Download Model
You can download the trained `.pth` model from Google Drive:
 [Download model.pth](https://drive.google.com/uc?id=1nRrLJ24jn6920RWPoa0Qpry8iNFfdpdo)
 
##  Setup
Install required dependency:
pip install gdown torch

# Load Model in Python
import torch
import gdown

# Google Drive file ID
file_id = "1nRrLJ24jn6920RWPoa0Qpry8iNFfdpdo"

# Download the model
url = f"https://drive.google.com/uc?id={file_id}"
gdown.download(url, "model.pth", quiet=False)

# Load the model
model = torch.load("model.pth", map_location="cpu")
model.eval()
