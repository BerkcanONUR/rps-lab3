import os
import numpy as np
import streamlit as st
import keras
from PIL import Image

CLASS_NAMES = ["rock", "paper", "scissors"]
IMG_SIZE = 224

PREPROCESS = {
    "EfficientNetB0": keras.applications.efficientnet.preprocess_input,
    "MobileNetV2": keras.applications.mobilenet_v2.preprocess_input,
    "VGG16": keras.applications.vgg16.preprocess_input,
    "ResNet50": keras.applications.resnet50.preprocess_input,
}


@st.cache_resource
def load_model(name):
    return keras.models.load_model(f"{name}_final.keras")


available = [n for n in PREPROCESS if os.path.exists(f"{n}_final.keras")]

st.title("Rock Paper Scissors Classifier")
st.write("Lab Assignment 3, Deep Learning, VIZJA University. Berkcan Onur.")
st.write("Upload a hand image and choose a model. The models were trained with transfer learning on the TensorFlow Rock-Paper-Scissors dataset.")

model_name = st.selectbox("Model", available)
uploaded = st.file_uploader("Hand image", type=["jpg", "jpeg", "png", "webp"])

if uploaded is not None and model_name:
    image = Image.open(uploaded).convert("RGB")
    st.image(image, width=300)
    x = np.asarray(image.resize((IMG_SIZE, IMG_SIZE)), dtype=np.float32)[None, ...]
    x = PREPROCESS[model_name](x)
    probs = load_model(model_name).predict(x, verbose=0)[0]
    best = int(np.argmax(probs))
    st.subheader(f"Prediction: {CLASS_NAMES[best]} ({probs[best]:.2f})")
    st.bar_chart({"probability": {CLASS_NAMES[i]: float(probs[i]) for i in range(3)}})

st.subheader("Test results")
st.markdown("""
| Model | Test accuracy | Macro F1 | Size (MB) | Inference (ms/image) |
|---|---|---|---|---|
| VGG16 | 0.973 | 0.973 | 56.2 | 7.10 |
| ResNet50 | 0.962 | 0.962 | 90.6 | 4.64 |
| EfficientNetB0 | 0.952 | 0.951 | 16.3 | 2.76 |
| MobileNetV2 | 0.901 | 0.898 | 9.2 | 2.45 |
""")
