import streamlit as st
import numpy as np
import joblib
from tensorflow.keras.applications import ResNet50, DenseNet121, MobileNetV2
from tensorflow.keras.applications.resnet50 import preprocess_input as resnet_preprocess
from tensorflow.keras.applications.densenet import preprocess_input as densenet_preprocess
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input as mobilenet_preprocess
from tensorflow.keras.preprocessing.image import img_to_array
from PIL import Image

# -----------------------------
# Streamlit Page Config
# -----------------------------
st.set_page_config(page_title="🌿 Plant Disease Detection", layout="centered")


# -----------------------------
# Load Models and Objects

# -----------------------------
@st.cache_resource
def load_all():
    # Hybrid Stacking Model
    model = joblib.load("plant_hybrid_stacking.pkl")
    scaler = joblib.load("scaler.pkl")
    label_encoder = joblib.load("label_encoder.pkl")

    # Pre-trained CNN models for feature extraction
    resnet_model = ResNet50(weights="imagenet", include_top=False, pooling="avg")
    densenet_model = DenseNet121(weights="imagenet", include_top=False, pooling="avg")
    mobilenet_model = MobileNetV2(weights="imagenet", include_top=False, pooling="avg")

    return model, scaler, label_encoder, resnet_model, densenet_model, mobilenet_model


stacking_clf, scaler, le, resnet_model, densenet_model, mobilenet_model = load_all()


# -----------------------------
# Feature Extraction Functions
# -----------------------------
def extract_features(image, model, preprocess_func, size=(224, 224)):
    img = image.resize(size)
    img_array = img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_func(img_array)
    feat = model.predict(img_array, verbose=0)
    return feat.flatten()


def get_fusion_features(image):
    f1 = extract_features(image, resnet_model, resnet_preprocess)
    f2 = extract_features(image, densenet_model, densenet_preprocess)
    f3 = extract_features(image, mobilenet_model, mobilenet_preprocess)
    return np.concatenate([f1, f2, f3]).reshape(1, -1)


# -----------------------------
# Leaf Detection Function
# -----------------------------
def is_leaf(image, green_threshold=0.1):
    """
    Checks if the image contains a leaf based on green pixel ratio.
    Returns True if likely a leaf, False otherwise.
    """
    img_array = np.array(image)
    # Normalize to 0-1
    img_norm = img_array / 255.0
    r, g, b = img_norm[:, :, 0], img_norm[:, :, 1], img_norm[:, :, 2]
    green_ratio = np.sum((g > r) & (g > b)) / (img_array.shape[0] * img_array.shape[1])
    return green_ratio > green_threshold


# -----------------------------
# Streamlit UI
# -----------------------------
st.title("🌿 Plant Disease Detection App")
st.write("Upload a plant leaf image to detect its disease using **Hybrid CNN + Stacking Ensemble** model.")

uploaded_file = st.file_uploader("📤 Upload an image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    try:
        # Open image
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption="Uploaded Image", use_column_width=True)

        # -----------------------------
        # Check if the image is a leaf
        # -----------------------------
        if not is_leaf(image):
            st.warning("⚠️ The uploaded image does not appear to be a leaf. Please upload a valid leaf image.")
            st.stop()

        # -----------------------------
        # Extract Features and Predict
        # -----------------------------
        with st.spinner("🔍 Analyzing image..."):
            features = get_fusion_features(image)
            features_scaled = scaler.transform(features)
            pred = stacking_clf.predict(features_scaled)[0]
            pred_class = le.inverse_transform([pred])[0]
            probs = stacking_clf.predict_proba(features_scaled)[0]

        # Display prediction
        st.success(f"✅ Prediction: **{pred_class}**")
        st.subheader("📊 Class Probabilities")
        prob_dict = {cls: f"{probs[i] * 100:.2f}%" for i, cls in enumerate(le.classes_)}
        st.json(prob_dict)

    except Exception as e:
        st.error(f"❌ Error processing image: {e}")
