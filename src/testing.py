import argparse
import time
import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent

parser = argparse.ArgumentParser()
parser.add_argument("--input", required=True, help="Path to processed dataset (.csv)")
parser.add_argument("--features", required=True, choices=["6", "18"], help="Feature configuration")
args = parser.parse_args()

MODELS_DIR = PROJECT_ROOT / "models" / f"{args.features}_features"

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

modelos_guardados = {}

for archivo in MODELS_DIR.glob("*.joblib"):
    if archivo.name != "StandardScaler.joblib":
        modelos_guardados[archivo.stem] = joblib.load(archivo)

scaler_guardado = joblib.load(MODELS_DIR / "StandardScaler.joblib")
X_test_scaled = scaler_guardado.transform(X_test)

results_test = []
y_test_phishing = (y_test == 0).astype(int)

for name, model in modelos_guardados.items():
    if name in ["LogisticRegression", "KNN"]:
        x_test_model = X_test_scaled
    else:
        x_test_model = X_test

    t1 = time.perf_counter()
    umbral = 0.75
    y_prob = model.predict_proba(x_test_model)[:, 0]
    y_pred = np.where(y_prob >= umbral, 0, 1)
    infer_time = time.perf_counter() - t1

    results_test.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, zero_division=0, pos_label=0),
        "Recall": recall_score(y_test, y_pred, zero_division=0, pos_label=0),
        "F1": f1_score(y_test, y_pred, zero_division=0, pos_label=0),
        "ROC_AUC": roc_auc_score(y_test_phishing, y_prob),
        "Infer_s": round(infer_time, 4),
    })

results_test_df = pd.DataFrame(results_test)
print(results_test_df.to_string(index=False))
