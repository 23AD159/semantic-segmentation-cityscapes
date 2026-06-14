import streamlit as st
import torch
import cv2
import numpy as np
from PIL import Image
from torchvision import transforms
import torchvision
import os

# ---------------------------
# DEVICE
# ---------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------------------------
# Load model
# ---------------------------
model = torchvision.models.segmentation.deeplabv3_resnet50(pretrained=False)
model.classifier[4] = torch.nn.Conv2d(256, 19, kernel_size=1)

MODEL_PATH = "model.pth"

if os.path.exists(MODEL_PATH):
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device), strict=False)
    st.success("✅ Model loaded successfully")
else:
    st.warning("⚠️ model.pth not found — using untrained model")

model = model.to(device)
model.eval()

# ---------------------------
# Transform
# ---------------------------
transform = transforms.Compose([
    transforms.Resize((256, 512)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# ---------------------------
# Color Map (Cityscapes 19 classes)
# ---------------------------
colors = np.array([
    [128, 64, 128], [244, 35, 232], [70, 70, 70], [102, 102, 156],
    [190, 153, 153], [153, 153, 153], [250, 170, 30], [220, 220, 0],
    [107, 142, 35], [152, 251, 152], [70, 130, 180], [220, 20, 60],
    [255, 0, 0], [0, 0, 142], [0, 0, 70], [0, 60, 100],
    [0, 80, 100], [0, 0, 230], [119, 11, 32]
], dtype=np.uint8)

# ---------------------------
# Prediction function
# ---------------------------
def predict(image):
    if image.mode != "RGB":
        image = image.convert("RGB")

    original = np.array(image)
    resized = cv2.resize(original, (512, 256))

    input_tensor = transform(Image.fromarray(resized)).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(input_tensor)['out']
        pred = torch.argmax(output, dim=1).squeeze().cpu().numpy()

    pred_color = colors[pred]

    return original, resized, pred_color

# ---------------------------
# UI
# ---------------------------
st.title("🚗 Semantic Segmentation - Cityscapes")
st.write("Upload a street image to see segmentation")

uploaded_file = st.file_uploader("Upload Image", type=["jpg", "png", "jpeg"])

if uploaded_file:
    image = Image.open(uploaded_file)

    st.subheader("📷 Original Image")
    st.image(image, use_container_width=True)

    with st.spinner("🔍 Running segmentation..."):
        original, resized, pred_color = predict(image)

    st.subheader("🎯 Segmentation Mask")
    st.image(pred_color, use_container_width=True)

    # Overlay
    overlay = (0.6 * resized + 0.4 * pred_color).astype(np.uint8)

    st.subheader("🧠 Overlay Output")
    st.image(overlay, use_container_width=True)

    st.success("✅ Done!")