# ------------------------------------------------
# Hybrid Plant Disease Classifier (ResNet + DenseNet + Stacking + Fine-tuning)
# ------------------------------------------------
import os
import numpy as np
from tensorflow.keras.applications import ResNet50, DenseNet121, MobileNetV2
from tensorflow.keras.applications.resnet50 import preprocess_input as resnet_preprocess
from tensorflow.keras.applications.densenet import preprocess_input as densenet_preprocess
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input as mobilenet_preprocess
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.models import Model
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, classification_report
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from tqdm import tqdm
from PIL import Image

# -----------------------------
# Dataset Paths
# -----------------------------
base_folder = r"D:\Plant diseses\balanced_dataset_split"
train_folder = os.path.join(base_folder, "train")
valid_folder = os.path.join(base_folder, "valid")
test_folder  = os.path.join(base_folder, "test")

# -----------------------------
# Load CNN backbones
# -----------------------------
print("🔄 Loading CNN backbones...")
resnet_model = ResNet50(weights="imagenet", include_top=False, pooling="avg")
densenet_model = DenseNet121(weights="imagenet", include_top=False, pooling="avg")
mobilenet_model = MobileNetV2(weights="imagenet", include_top=False, pooling="avg")


# Fine-tune last layers
for layer in resnet_model.layers[-30:]:
    layer.trainable = True
for layer in densenet_model.layers[-20:]:
    layer.trainable = True
for layer in mobilenet_model.layers[-20:]:
    layer.trainable = True

resnet_model.trainable = True
densenet_model.trainable = True
mobilenet_model.trainable = True

# -----------------------------
# Feature Extraction
# -----------------------------
def extract_features(folder, model, preprocess_func, size=(224,224)):
    X, y = [], []
    classes = sorted(os.listdir(folder))
    for cls in tqdm(classes, desc=f"Extracting from {os.path.basename(folder)}"):
        cls_path = os.path.join(folder, cls)
        if not os.path.isdir(cls_path):
            continue
        for img_file in os.listdir(cls_path):
            if not img_file.lower().endswith((".jpg",".jpeg",".png")):
                continue
            img_path = os.path.join(cls_path, img_file)
            try:
                with Image.open(img_path) as im:
                    im.verify()
                img = load_img(img_path, target_size=size)
                img_array = img_to_array(img)
                img_array = np.expand_dims(img_array, axis=0)
                img_array = preprocess_func(img_array)
                feat = model.predict(img_array, verbose=0)
                X.append(feat.flatten())
                y.append(cls)
            except Exception as e:
                print("Skipping corrupted image:", img_path, e)
    return np.array(X), np.array(y)

# -----------------------------
# Extract / Load Features
# -----------------------------
if all(os.path.exists(f) for f in [
    "resnet_train.npy","resnet_valid.npy","resnet_test.npy",
    "densenet_train.npy","densenet_valid.npy","densenet_test.npy",
    "mobilenet_train.npy", "mobilenet_valid.npy", "mobilenet_test.npy",
    "y_train.npy","y_valid.npy","y_test.npy"
]):
    print("✅ Loading saved features...")
    X_resnet_train = np.load("resnet_train.npy")
    X_resnet_valid = np.load("resnet_valid.npy")
    X_resnet_test  = np.load("resnet_test.npy")
    X_dense_train  = np.load("densenet_train.npy")
    X_dense_valid  = np.load("densenet_valid.npy")
    X_dense_test   = np.load("densenet_test.npy")
    X_mobile_train = np.load("mobilenet_train.npy")
    X_mobile_valid = np.load("mobilenet_valid.npy")
    X_mobile_test = np.load("mobilenet_test.npy")
    y_train = np.load("y_train.npy")
    y_valid = np.load("y_valid.npy")
    y_test  = np.load("y_test.npy")
else:
    print("🔄 Extracting features for train/valid/test sets...")
    X_resnet_train, y_train = extract_features(train_folder, resnet_model, resnet_preprocess)
    X_resnet_valid, y_valid = extract_features(valid_folder, resnet_model, resnet_preprocess)
    X_resnet_test,  y_test  = extract_features(test_folder,  resnet_model, resnet_preprocess)

    X_dense_train, _ = extract_features(train_folder, densenet_model, densenet_preprocess)
    X_dense_valid, _ = extract_features(valid_folder, densenet_model, densenet_preprocess)
    X_dense_test,  _ = extract_features(test_folder,  densenet_model, densenet_preprocess)

    X_mobile_train, _ = extract_features(train_folder, mobilenet_model, mobilenet_preprocess)
    X_mobile_valid, _ = extract_features(valid_folder, mobilenet_model, mobilenet_preprocess)
    X_mobile_test, _ = extract_features(test_folder, mobilenet_model, mobilenet_preprocess)

    np.save("resnet_train.npy", X_resnet_train)
    np.save("resnet_valid.npy", X_resnet_valid)
    np.save("resnet_test.npy",  X_resnet_test)
    np.save("densenet_train.npy", X_dense_train)
    np.save("densenet_valid.npy", X_dense_valid)
    np.save("densenet_test.npy",  X_dense_test)
    np.save("mobilenet_train.npy", X_mobile_train)
    np.save("mobilenet_valid.npy", X_mobile_valid)
    np.save("mobilenet_test.npy", X_mobile_test)
    np.save("y_train.npy", y_train)
    np.save("y_valid.npy", y_valid)
    np.save("y_test.npy", y_test)
    print("✅ Features extracted & saved.")

# -----------------------------
# Fusion Features

X_train = np.concatenate([X_resnet_train, X_dense_train, X_mobile_train], axis=1)
X_valid = np.concatenate([X_resnet_valid, X_dense_valid, X_mobile_valid], axis=1)
X_test  = np.concatenate([X_resnet_test, X_dense_test, X_mobile_test], axis=1)

# -----------------------------
# Encode Labels + Scale Features
# -----------------------------
le = LabelEncoder()
y_train_enc = le.fit_transform(y_train)
y_valid_enc = le.transform(y_valid)
y_test_enc  = le.transform(y_test)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_valid_scaled = scaler.transform(X_valid)
X_test_scaled  = scaler.transform(X_test)

# -----------------------------
# Stacking Ensemble Classifier
# -----------------------------
xgb_clf = XGBClassifier(n_estimators=800, max_depth=6, learning_rate=0.05,
                        subsample=0.8, colsample_bytree=0.8, random_state=42, use_label_encoder=False, eval_metric="mlogloss")
lgb_clf = LGBMClassifier(n_estimators=800, learning_rate=0.05, num_leaves=64, subsample=0.8, colsample_bytree=0.8, random_state=42)
rf_clf = RandomForestClassifier(n_estimators=300, max_depth=18, class_weight="balanced", random_state=42)

stacking_clf = StackingClassifier(
    estimators=[('xgb', xgb_clf), ('lgb', lgb_clf), ('rf', rf_clf)],
    final_estimator=LogisticRegression(max_iter=1000),
    cv=5
)

# -----------------------------
# Train
# -----------------------------
print("🚀 Training Stacking Classifier...")
stacking_clf.fit(X_train_scaled, y_train_enc)

# -----------------------------
# Evaluate
# -----------------------------
y_train_pred = stacking_clf.predict(X_train_scaled)
y_valid_pred = stacking_clf.predict(X_valid_scaled)
y_test_pred  = stacking_clf.predict(X_test_scaled)

print("\n✅ Final Hybrid Model Results (Stacking + Fine-tuning):")
print(f"Training Accuracy:   {accuracy_score(y_train_enc, y_train_pred)*100:.2f}%")
print(f"Validation Accuracy: {accuracy_score(y_valid_enc, y_valid_pred)*100:.2f}%")
print(f"Test Accuracy:       {accuracy_score(y_test_enc, y_test_pred)*100:.2f}%")
print("\nClassification Report (Test):\n",
      classification_report(y_test_enc, y_test_pred, target_names=le.classes_))

# -----------------------------
# Save Model + Scaler + Encoder
# -----------------------------
import joblib
joblib.dump(stacking_clf, "plant_hybrid_stacking.pkl")
joblib.dump(scaler, "scaler.pkl")
joblib.dump(le, "label_encoder.pkl")
print("💾 Model, Scaler, and LabelEncoder saved successfully.")