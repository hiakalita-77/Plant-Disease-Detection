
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


# Application interface
st.title("🌿 Plant Disease Detection")

st.write(
    "Plant disease classification using Hybrid CNN "
    "and Stacking Ensemble Learning."
)

st.write(
    "Upload a plant leaf image to identify "
    "the possible disease."
)

uploaded_file = st.file_uploader(
    "Upload a leaf image",
    type=["jpg", "jpeg", "png"]
)


# Image prediction
if uploaded_file is not None:

    try:

        image = Image.open(uploaded_file).convert("RGB")

        st.image(
            image,
            caption="Uploaded Leaf Image",
            use_container_width=True
        )

        if not is_leaf(image):

            st.warning(
                "The uploaded image may not contain "
                "a valid plant leaf. Diseased leaves "
                "may also have less green colour."
            )

        if st.button("Predict Disease"):

            with st.spinner(
                "Loading models and analysing the image..."
            ):

                (
                    model,
                    scaler,
                    label_encoder,
                    resnet,
                    densenet,
                    mobilenet
                ) = load_all()

                features = extract_features(
                    image,
                    resnet,
                    densenet,
                    mobilenet
                )

                scaled_features = scaler.transform(features)

                prediction = model.predict(scaled_features)

                predicted_disease = label_encoder.inverse_transform(
                    np.asarray(prediction, dtype=int)
                )[0]

                probabilities = model.predict_proba(
                    scaled_features
                )[0]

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

            class_names = label_encoder.inverse_transform(
                np.asarray(model.classes_, dtype=int)
            )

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
