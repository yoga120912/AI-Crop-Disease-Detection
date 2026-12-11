
import json
from pathlib import Path
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

BASE_DIR = Path(__file__).resolve().parent
model_path = BASE_DIR / "models" / "crop_disease_model.keras"
classes_path = BASE_DIR / "models" / "disease_labels.json"

st.set_page_config(page_title="Crop Disease Detection", page_icon="🌱")
st.title("🌱 AI for Crop Disease Detection")
st.write("Upload a clear crop-leaf image to receive an AI classification.")

st.warning(
    "Educational prototype only. Predictions may be incorrect. "
    "Confirm disease diagnoses with an agricultural expert."
)

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(model_path)

if not model_path.exists() or not classes_path.exists():
    st.error("Model or disease labels file is missing.")
    st.stop()

with open(classes_path, "r") as f:
    class_names = json.load(f)

uploaded = st.file_uploader(
    "Choose a crop leaf image",
    type=["jpg", "jpeg", "png"]
)

if uploaded:
    image = Image.open(uploaded).convert("RGB")
    st.image(image, caption="Uploaded leaf image", use_container_width=True)

    resized = image.resize((224, 224))
    array = np.asarray(resized, dtype=np.float32)
    array = np.expand_dims(array, axis=0)
    array = preprocess_input(array)

    model = load_model()
    probabilities = model.predict(array, verbose=0)[0]

    index = int(np.argmax(probabilities))

    st.subheader("AI Prediction")
    st.success(
        f"{class_names[index]} — model score: "
        f"{probabilities[index] * 100:.2f}%"
    )

    st.write("Other predicted classes")
    top_indices = np.argsort(probabilities)[::-1][:5]

    for i in top_indices:
        st.write(f"**{class_names[i]}**")
        st.progress(float(probabilities[i]))
        st.caption(f"{probabilities[i] * 100:.2f}%")

    st.caption(
        "The model score is not a guarantee of diagnostic accuracy. "
        "This model has limited test performance."
    )
