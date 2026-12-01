import json
import numpy as np
import streamlit as st
import tensorflow as tf
from tensorflow import keras
from PIL import Image

st.set_page_config(page_title="Bird or Drone?", page_icon="🛩️", layout="centered")
IMG_SIZE = (224, 224)
ICONS = {"bird": "🐦", "drone": "🛩️"}


@st.cache_resource
def load_assets():
    """Load the saved model and class names once (not on every click)."""
    model = keras.models.load_model("best_model.keras", compile=False)
    with open("class_names.json") as f:
        class_names = json.load(f)
    return model, class_names


def predict(model, class_names, image):
    """Same steps as in training: resize to 224x224, scale pixels to [0, 1]."""
    arr = tf.image.resize(np.array(image, dtype="float32"), IMG_SIZE).numpy() / 255.0
    p = float(model.predict(arr[np.newaxis, ...], verbose=0)[0][0])   # probability of class_names[1] (drone)
    label = class_names[1] if p >= 0.5 else class_names[0]
    confidence = p if p >= 0.5 else 1 - p
    return label, confidence


model, class_names = load_assets()

st.title("🐦 Bird vs Drone 🛩️")
st.caption("Aerial object classifier: upload a photo and the model tells you what it sees.")

with st.sidebar:
    st.header("About")
    st.write("A deep-learning model (CNN / transfer learning) trained on aerial images "
             "to tell birds from drones. Useful for airport safety, wildlife protection and airspace security.")
    st.write("**Tips:** use a clear photo where the object is visible. Very small or blurry objects are harder to classify.")

file = st.file_uploader("Choose an image (jpg, jpeg or png)", type=["jpg", "jpeg", "png"])

if file is not None:
    image = Image.open(file).convert("RGB")
    st.image(image, caption="Uploaded image", use_container_width=True)

    with st.spinner("Analysing the image..."):
        label, confidence = predict(model, class_names, image)

    st.subheader(f"Prediction: {ICONS.get(label, '')} {label.upper()}")
    st.metric("Confidence", f"{confidence * 100:.1f}%")
    st.progress(float(confidence))
    if confidence < 0.70:
        st.warning("The model is not very sure. Try a clearer image.")
else:
    st.info("Upload an image to get a prediction.")
