
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# Page configuration
st.set_page_config(
    page_title="Flower Classification System",
    page_icon="🌸",
    layout="centered"
)

# Custom styling
st.markdown("""
<style>
.stApp {
    background-color: white;
}
h1, h2, h3, p, label {
    color: #222222 !important;
}
</style>
""", unsafe_allow_html=True)

# Title
st.title("🌸 Flower Classification System")
st.markdown("### Deep Learning Based Image Classification")
st.write(
    "Upload a flower image to identify its species "
    "using our trained CNN model."
)

st.divider()

# Load model
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("flower_species_cnn_original.keras")

model = load_model()

# Class names
class_names = [
    "Daisy",
    "Dandelion",
    "Roses",
    "Sunflowers",
    "Tulips"
]

# Image upload
st.subheader("Image Classification")

uploaded_file = st.file_uploader(
    "Upload Flower Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(image, caption="Uploaded Flower Image",
             use_container_width=True)

    if st.button("🌼 Predict Flower", type="primary"):

        resized_image = image.resize((128, 128))

        image_array = np.array(resized_image) / 255.0
        image_array = np.expand_dims(image_array, axis=0)

        predictions = model.predict(image_array, verbose=0)[0]

        predicted_index = np.argmax(predictions)
        predicted_flower = class_names[predicted_index]
        confidence = predictions[predicted_index] * 100

        st.success("Prediction Completed!")

        st.subheader("Classification Result")
        st.write(f"**Predicted Flower:** {predicted_flower}")
        st.write(f"**Confidence:** {confidence:.2f}%")

        st.markdown("#### Prediction Scores")

        for i, flower in enumerate(class_names):
            st.write(f"{flower}: {predictions[i] * 100:.2f}%")

st.divider()

# About model
st.subheader("About the Model")

st.markdown("""
| Model Detail | Description |
|---|---|
| Algorithm | CNN |
| Input Image Size | 128 × 128 pixels |
| Flower Categories | 5 |
| Framework | TensorFlow / Keras |

**Project:** BTech Data Science Mini Project
""")
