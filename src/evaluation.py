import argparse
import time
import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)
from xgboost import XGBClassifier

PROJECT_ROOT = Path(__file__).resolve().parent.parent

parser = argparse.ArgumentParser()
parser.add_argument("--input", required=True, help="Path to processed dataset (.csv)")
parser.add_argument("--features", required=True, choices=["6", "18"], help="Feature configuration")
args = parser.parse_args()

MODEL_DIR = PROJECT_ROOT / "models" / f"{args.features}_features"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(args.input)
df = df.drop(columns=["Unnamed: 0"], errors="ignore")
df = df.drop(columns=["Original_URL:"])

TARGET_COL = "label"
X = df.drop(columns=[TARGET_COL])
y = df[TARGET_COL]

X_trainval, X_test, y_trainval, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42
)
X_train, X_val, y_train, y_val = train_test_split(
    X_trainval, y_trainval, test_size=0.25, stratify=y_trainval, random_state=42
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)

joblib.dump(scaler, MODEL_DIR / "StandardScaler.joblib")

models = {
    "LogisticRegression": (
        LogisticRegression(max_iter=2000, random_state=42),
        X_train_scaled,
        X_val_scaled,
    ),

    "DecisionTree": (
        DecisionTreeClassifier(random_state=42),
        X_train,
        X_val,
    ),

    "XGBoost": (
        XGBClassifier(
            n_estimators=200,
            learning_rate=0.1,
            max_depth=10,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1,
        ),
        X_train,
        X_val,
    ),

    "KNN": (
        KNeighborsClassifier(
            n_neighbors=50,
            algorithm="kd_tree",
            n_jobs=-1,
            weights="distance"
        ),
        X_train_scaled,
        X_val_scaled,
    ),

    "Random Forest": (
        RandomForestClassifier(
            n_estimators=120,
            random_state=42,
            criterion="log_loss",
            max_depth=30,
            n_jobs=-1
        ),
        X_train,
        X_val,
    ),
}

results = []
y_val_phishing = (y_val == 0).astype(int)

for name, (model, x_tr, x_va) in models.items():
    t0 = time.perf_counter()
    model.fit(x_tr, y_train)
    train_time = time.perf_counter() - t0

    joblib.dump(model, MODEL_DIR / f"{name}.joblib")

    t1 = time.perf_counter()
    umbral = 0.75
    y_prob = model.predict_proba(x_va)[:, 0]
    y_pred = np.where(y_prob >= umbral, 0, 1)
    infer_time = time.perf_counter() - t1

    results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_val, y_pred),
        "Precision": precision_score(y_val, y_pred, zero_division=0, pos_label=0),
        "Recall": recall_score(y_val, y_pred, zero_division=0, pos_label=0),
        "F1": f1_score(y_val, y_pred, zero_division=0, pos_label=0),
        "ROC_AUC": roc_auc_score(y_val_phishing, y_prob),
        "Train_s": round(train_time, 3),
        "Infer_s": round(infer_time, 4),
    })

results_df = pd.DataFrame(results)
print(results_df.to_string(index=False))
print(f"\nModels and scaler saved to: {MODEL_DIR}")

