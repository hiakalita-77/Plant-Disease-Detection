import os
import numpy as np
import joblib
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, classification_report
from sklearn.ensemble import RandomForestClassifier, VotingClassifier, StackingClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression

# -----------------------------
# Load Features (already extracted)
# -----------------------------
X_resnet_train = np.load("resnet_train.npy")
X_resnet_valid = np.load("resnet_valid.npy")
X_resnet_test  = np.load("resnet_test.npy")
X_dense_train  = np.load("densenet_train.npy")
X_dense_valid  = np.load("densenet_valid.npy")
X_dense_test   = np.load("densenet_test.npy")

y_train = np.load("y_train.npy")
y_valid = np.load("y_valid.npy")
y_test  = np.load("y_test.npy")

# Fusion
X_train = np.concatenate([X_resnet_train, X_dense_train], axis=1)
X_valid = np.concatenate([X_resnet_valid, X_dense_valid], axis=1)
X_test  = np.concatenate([X_resnet_test,  X_dense_test], axis=1)

# Encode Labels + Scale
le = LabelEncoder()
y_train_enc = le.fit_transform(y_train)
y_valid_enc = le.transform(y_valid)
y_test_enc  = le.transform(y_test)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_valid_scaled = scaler.transform(X_valid)
X_test_scaled  = scaler.transform(X_test)

# -----------------------------
# Define Models (CPU Optimized)
# -----------------------------
xgb_clf = XGBClassifier(
    n_estimators=1200, max_depth=6, learning_rate=0.05,
    subsample=0.8, colsample_bytree=0.8,
    reg_lambda=2, random_state=42,
    tree_method="hist", n_jobs=-1,
    use_label_encoder=False, eval_metric="mlogloss"
)

lgb_clf = LGBMClassifier(
    n_estimators=1200, learning_rate=0.05,
    num_leaves=64, subsample=0.8, colsample_bytree=0.8,
    reg_lambda=2, random_state=42,
    n_jobs=-1
)

rf_clf = RandomForestClassifier(
    n_estimators=500, max_depth=20,
    class_weight="balanced", random_state=42,
    n_jobs=-1
)

# Voting Ensemble
voting_clf = VotingClassifier(
    estimators=[('xgb', xgb_clf), ('lgb', lgb_clf), ('rf', rf_clf)],
    voting='soft',
    weights=[2,2,1], n_jobs=-1
)

# Stacking Ensemble
stacking_clf = StackingClassifier(
    estimators=[('xgb', xgb_clf), ('lgb', lgb_clf), ('rf', rf_clf)],
    final_estimator=LogisticRegression(max_iter=2000),
    cv=5, n_jobs=-1
)

models = {
    "XGBoost": xgb_clf,
    "LightGBM": lgb_clf,
    "RandomForest": rf_clf,
    "VotingEnsemble": voting_clf,
    "StackingEnsemble": stacking_clf
}

# -----------------------------
# Train + Evaluate All Models
# -----------------------------
best_acc = 0
best_model = None
for name, model in models.items():
    print(f"\n🚀 Training {name}...")
    model.fit(X_train_scaled, y_train_enc)

    y_valid_pred = model.predict(X_valid_scaled)
    y_test_pred  = model.predict(X_test_scaled)

    valid_acc = accuracy_score(y_valid_enc, y_valid_pred)*100
    test_acc  = accuracy_score(y_test_enc, y_test_pred)*100

    print(f"{name} → Validation: {valid_acc:.2f}% | Test: {test_acc:.2f}%")

    if test_acc > best_acc:
        best_acc = test_acc
        best_model = (name, model)

# -----------------------------
# Save Best Model
# -----------------------------
if best_model:
    joblib.dump(best_model[1], "best_model.pkl")
    joblib.dump(scaler, "scaler.pkl")
    joblib.dump(le, "label_encoder.pkl")
    print(f"\n✅ Best Model: {best_model[0]} with Test Accuracy = {best_acc:.2f}%")
    print("💾 Model, Scaler, LabelEncoder saved successfully.")
