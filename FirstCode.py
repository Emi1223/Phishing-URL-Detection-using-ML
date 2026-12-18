# Módulo de importación de librerias, aqui importamos todo lo necesario de las distintas librerias (Modelos, Librerias Completas y más).
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay, PrecisionRecallDisplay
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

# Aqui leemos el CSV con el dataset, luego inicializamos un path para guardar las figuras que generaremos con mathploit con información del experimento
# después quitamos la columna "Unnamed: 0", la cual es una columna de indices que causa sesgos fuertes en modelos de arbol dado que no aporta información relevante. (Noise)
df = pd.read_csv(r"C:\Users\helen\Downloads\ProcessedDataforTestWithoutURLs.csv")
figuras = Path(r"C:\Users\helen\Downloads")
df = df.drop(columns=["Unnamed: 0"], errors='ignore')

# Aqui definimos la columna objetivo, en este caso es "label" donde se almacenan los valores de 0 = maliciosa y 1 = benigna, esto con el objetivo de separar nuestro dataset para realizar el entrenamiento y test
# Es importante dado que sin ello tendriamos un leak de datos (data leakage) al modelo, es decir, sabria de antemano si los datos dados corresponden a un positivo o a un negativo (benigno / malicioso)
# Separamos en X (Caracteristicas) y Y (Etiqueta)
TARGET_COL = "label"
X = df.drop(columns=[TARGET_COL])
y = df[TARGET_COL]

# Aqui separamos X y Y en 4 Data Frames distintos, X_train son las caracteristicas de entrenamiento, X_test son las caracteristicas para el test, Y_train son las etiquetas para el entrenamiento del modelo,
# Y_test son las etiquetas para el test del modelo, usamos las funcion train_test_split de la libreria Sci-Kit Learn para realizar estas operaciones, usamos stratify para mantener la proporción de clases
X_trainval, X_test, y_trainval, y_test = train_test_split(X, y, test_size=0.20, stratify=y, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_trainval, y_trainval, test_size=0.25, stratify=y_trainval, random_state=42)

# Aqui escalamos los datos para los modelos basados en distancias o pesos (En este caso KNN o LogisticRegression), estos modelos pueden verse afectados por datos muy grandes en ciertas caracteristicas i.e Longitud 
# Por esto es crucial aplicar un escalado de datos, en busca de un buen funcionamiento del modelo 
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)

# En este bloque declaramos todos los modelos a utilizar junto con sus hiperparámetros, uno de estos parámetros repetido, es la semilla del generador aleatorio para la partición, la cual definimos fija como 
# random_state=42, esto con la finalidad de obtener reproducibilidad en nuestros experimentos, además permitiendonos ajustar hiperparametros en base a resultados, asegurandonos de que los ajustes realizados 
# surtieron efecto en el resultado final. Esta sección estara mejor explicada en el paper.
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
            algorithm='kd_tree',
            n_jobs=-1,
            weights='distance'
        ),
        X_train_scaled,
        X_val_scaled,
    ),

    "Random Forest": (
        RandomForestClassifier(
            n_estimators=125,
            random_state=42,
            criterion='log_loss',
            max_depth=10,
            n_jobs=-1
        ),
        X_train,
        X_val,
    ),
}

# Por ultimo, para entrenar los modelos y analizar los resultados utilizamos un ciclo for, en el cual primero realizamos el entrenamiento, con (model, x_tr, x_te) esto es nuestra estructura en la sección anterior
# Contamos el tiempo que tarda el modelo en entrenarse mediante time.perf_counter - t0 (tiempo transcurrido antes de comenzar a entrenar el modelo), posteriormente, contamos el tiempo que tarda el modelo en realizar
# las predicciones del test mediante time.perf_counter - t1 (tiempo transcurrido antes de comenzar la inferencia), por ultimo a nuestra lista de resultados añadimos un diccionario con la información de cada modelo
# en esa información se encuentran metricas como F1-Score, Recall, Accuracy, Precision, ROC_AUC, Train_s (Tiempo), Infer_s (Tiempo), etc.
results = []
y_val_phishing = (y_val == 0).astype(int)
for name, (model, x_tr, x_va) in models.items():
    t0 = time.perf_counter()
    model.fit(x_tr, y_train)
    train_time = time.perf_counter() - t0

    t1 = time.perf_counter()
    y_pred = model.predict(x_va)
    infer_time = time.perf_counter() - t1
    y_prob = model.predict_proba(x_va)[:, 0]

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
