
import logging

import streamlit as st
import numpy as np
import joblib

from pathlib import Path
from PIL import Image
from huggingface_hub import hf_hub_download

from tensorflow.keras.applications import (
    ResNet50,
    DenseNet121,
    MobileNetV2
)

from tensorflow.keras.applications.resnet50 import (
    preprocess_input as resnet_preprocess
)

from tensorflow.keras.applications.densenet import (
    preprocess_input as densenet_preprocess
)

from tensorflow.keras.applications.mobilenet_v2 import (
    preprocess_input as mobilenet_preprocess
)

from tensorflow.keras.preprocessing.image import img_to_array


# Page configuration
st.set_page_config(
    page_title="Plant Disease Detection",
    page_icon="🌿",
    layout="centered"
)

BASE_DIR = Path(__file__).resolve().parent
SAMPLE_DIR = BASE_DIR / "sample_data"
SAMPLES = {
    "Yellow leaf curl": "yellow_virus.jpg",
    "Target spot": "target_spot.jpg",
    "Leaf mold": "leaf_mold.jpg",
}


def select_sample(filename):
    st.session_state.selected_leaf = filename


def choose_sample():
    available = {
        label: filename for label, filename in SAMPLES.items()
        if (SAMPLE_DIR / filename).is_file()
    }
    if not available:
        st.info("Sample photos are unavailable. Choose Upload a photo to use your own.")
        return None

    if st.session_state.get("selected_leaf") not in available.values():
        select_sample(next(iter(available.values())))

    st.caption("Select a tomato leaf, then click Predict Disease. The labels below are from the dataset.")
    for column, (label, filename) in zip(st.columns(len(available)), available.items()):
        selected = st.session_state.selected_leaf == filename
        column.image(str(SAMPLE_DIR / filename), width="stretch")
        column.button(
            label,
            key=filename,
            icon=":material/check_circle:" if selected else ":material/radio_button_unchecked:",
            on_click=select_sample,
            args=(filename,),
            width="stretch",
        )
    return SAMPLE_DIR / st.session_state.selected_leaf


# Load trained model and CNN models
@st.cache_resource
def load_all():

    model_path = BASE_DIR / "plant_hybrid_stacking.pkl"

    if not model_path.exists():
        model_path = hf_hub_download(
            repo_id="Hiakalita-77/Plant-Disease-Detection-Model",
            filename="plant_hybrid_stacking.pkl"
        )

    model = joblib.load(model_path)

    scaler = joblib.load(BASE_DIR / "scaler.pkl")

    label_encoder = joblib.load(
        BASE_DIR / "label_encoder.pkl"
    )

    resnet = ResNet50(
        weights="imagenet",
        include_top=False,
        pooling="avg",
        input_shape=(224, 224, 3)
    )

    densenet = DenseNet121(
        weights="imagenet",
        include_top=False,
        pooling="avg",
        input_shape=(224, 224, 3)
    )

    mobilenet = MobileNetV2(
        weights="imagenet",
        include_top=False,
        pooling="avg",
        input_shape=(224, 224, 3)
    )

    return (
        model,
        scaler,
        label_encoder,
        resnet,
        densenet,
        mobilenet
    )


# Basic leaf image validation
def is_leaf(image):

    image_array = np.array(image.convert("RGB"))

    red = image_array[:, :, 0]
    green = image_array[:, :, 1]
    blue = image_array[:, :, 2]

    green_pixels = (green > red) & (green > blue)

    green_ratio = np.mean(green_pixels)

    return green_ratio > 0.1


# Extract features from CNN models
def extract_features(image, resnet, densenet, mobilenet):

    image = image.convert("RGB")
    image = image.resize((224, 224))

    image_array = img_to_array(image)
    image_array = np.expand_dims(image_array, axis=0)

    resnet_features = resnet.predict(
        resnet_preprocess(image_array.copy()),
        verbose=0
    )

    densenet_features = densenet.predict(
        densenet_preprocess(image_array.copy()),
        verbose=0
    )

    mobilenet_features = mobilenet.predict(
        mobilenet_preprocess(image_array.copy()),
        verbose=0
    )

    combined_features = np.concatenate(
        [
            resnet_features,
            densenet_features,
            mobilenet_features
        ],
        axis=1
    )

    return combined_features


def predict_leaf(image):
    model, scaler, encoder, resnet, densenet, mobilenet = load_all()
    features = extract_features(image, resnet, densenet, mobilenet)
    scaled = scaler.transform(features)
    prediction = model.predict(scaled)
    disease = encoder.inverse_transform(np.asarray(prediction, dtype=int))[0]
    probabilities = model.predict_proba(scaled)[0]
    classes = encoder.inverse_transform(np.asarray(model.classes_, dtype=int))
    return disease, probabilities, classes


# Application interface
st.title("🌿 Plant Disease Detection")

st.write(
    "Plant disease classification using Hybrid CNN "
    "and Stacking Ensemble Learning."
)

source = st.radio(
    "Image source",
    ["Try a sample", "Upload a photo"],
    horizontal=True,
    label_visibility="collapsed",
)
using_sample = source == "Try a sample"
if using_sample:
    image_source = choose_sample()
    st.caption(
        "Photos from [PlantVillage](https://github.com/spMohanty/PlantVillage-Dataset) "
        "by Mohanty, Hughes and Salathé · [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/)"
    )
else:
    image_source = st.file_uploader("Upload a leaf image", type=["jpg", "jpeg", "png"])


# Image prediction
if image_source is not None:

    try:

        with Image.open(image_source) as photo:
            image = photo.convert("RGB")
        if not using_sample:
            st.image(image, caption="Uploaded Leaf Image", width="stretch")

        if not is_leaf(image):

            st.warning(
                "The uploaded image may not contain "
                "a valid plant leaf. Diseased leaves "
                "may also have less green colour."
            )

        if using_sample:
            action, download = st.columns(2)
            download.download_button(
                "Download sample",
                data=image_source.read_bytes(),
                file_name=image_source.name,
                mime="image/jpeg",
                icon=":material/download:",
                on_click="ignore",
                width="stretch",
            )
        else:
            action = st.container()

        if action.button("Predict Disease", type="primary", width="stretch"):

            with st.spinner(
                "Loading models and analysing the image..."
            ):

                try:
                    result = predict_leaf(image)
                except IndexError as exc:
                    # The first request on Cloud can fail while the models warm up.
                    if str(exc) != "pop from empty list":
                        raise
                    logging.exception("First prediction failed. Retrying once.")
                    result = predict_leaf(image)

                predicted_disease, probabilities, class_names = result
                confidence = float(np.max(probabilities)) * 100

            st.subheader("Prediction Result")

            st.success(
                f"Predicted Disease: {predicted_disease}"
            )

            st.metric(
                "Model Confidence",
                f"{confidence:.2f}%"
            )

            st.progress(
                min(max(confidence / 100, 0.0), 1.0)
            )

            st.subheader("Class Probabilities")

            probability_results = {
                str(class_name): round(float(probability) * 100, 2)
                for class_name, probability in zip(
                    class_names,
                    probabilities
                )
            }

            st.json(probability_results)

    except Exception as e:

        st.error(f"An error occurred: {e}")


# Sidebar
st.sidebar.header("About the Project")

st.sidebar.write(
    "This project combines features extracted from "
    "three CNN architectures with a stacking "
    "ensemble classifier."
)

st.sidebar.subheader("CNN Models")

st.sidebar.write("- ResNet50")
st.sidebar.write("- DenseNet121")
st.sidebar.write("- MobileNetV2")

st.sidebar.subheader("Datasets")

st.sidebar.write("- PlantVillage")
st.sidebar.write("- PlantDoc")

st.sidebar.subheader("Project Links")

st.sidebar.markdown(
    "[GitHub Repository]"
    "(https://github.com/hiakalita-77/Plant-Disease-Detection)"
)

st.sidebar.markdown(
    "[Trained Model]"
    "(https://huggingface.co/Hiakalita-77/Plant-Disease-Detection-Model)"
)

st.divider()

st.caption(
    "Developed for academic purposes. Predictions "
    "should not replace professional agricultural advice."
)
